"""Batched double-precision observer on Torch CUDA tensors, compiled by bundled NVRTC."""
from pathlib import Path
import ctypes as ct
import numpy as np
import torch


def checked(status, name):
    if status:
        raise RuntimeError(f"{name} returned {status}")


class Kernel:
    def __init__(self):
        torch.empty(1, device="cuda")
        self.driver = ct.WinDLL("nvcuda.dll")
        dll, = [p for p in (Path(torch.__file__).parent/"lib").glob("nvrtc64_*.dll")
                if ".alt." not in p.name]
        rtc = ct.WinDLL(str(dll))
        program = ct.c_void_p()
        source = Path(__file__).with_name("observer.cu").read_bytes()
        checked(rtc.nvrtcCreateProgram(ct.byref(program), source, b"observer.cu", 0, None, None), "create")
        major, minor = torch.cuda.get_device_capability()
        options = (ct.c_char_p*2)(f"--gpu-architecture=compute_{major}{minor}".encode(), b"--fmad=false")
        result = rtc.nvrtcCompileProgram(program, len(options), options)
        if result:
            size = ct.c_size_t()
            rtc.nvrtcGetProgramLogSize(program, ct.byref(size))
            buf = ct.create_string_buffer(size.value)
            rtc.nvrtcGetProgramLog(program, buf)
            raise RuntimeError(buf.value.decode())
        size = ct.c_size_t()
        checked(rtc.nvrtcGetPTXSize(program, ct.byref(size)), "PTX size")
        ptx = ct.create_string_buffer(size.value)
        checked(rtc.nvrtcGetPTX(program, ptx), "PTX")
        checked(rtc.nvrtcDestroyProgram(ct.byref(program)), "destroy")
        self.module, self.function = ct.c_void_p(), ct.c_void_p()
        checked(self.driver.cuModuleLoadData(ct.byref(self.module), ptx), "module")
        checked(self.driver.cuModuleGetFunction(ct.byref(self.function), self.module, b"replay"), "function")

    def launch(self, tensors, dims, lanes):
        values = [ct.c_void_p(x.data_ptr()) for x in tensors] + [ct.c_int(n) for n in dims]
        args = (ct.c_void_p*len(values))(*(ct.addressof(v) for v in values))
        stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        checked(self.driver.cuLaunchKernel(self.function, (lanes+127)//128, 1, 1, 128, 1, 1,
                                           0, stream, args, None), "launch")


class Batch:
    def __init__(self, kernel, contexts, masks):
        self.kernel = kernel
        lengths = np.array([len(ctx["soft"]) for ctx in contexts], dtype=np.int32)
        self.width, self.heats = int(lengths.max()), len(lengths)
        self.periods = masks[0].shape[0]
        def stack(arrays, axis, dtype):
            shape = list(arrays[0].shape)
            shape[axis] = self.width
            padded = np.zeros((self.heats,*shape), dtype=dtype)
            for i, arr in enumerate(arrays):
                section = [slice(None)]*arr.ndim
                section[axis] = slice(arr.shape[axis])
                padded[(i,*section)] = arr
            return torch.as_tensor(padded, device="cuda")
        self.inputs = [stack([ctx[key] for ctx in contexts],0,dtype) for key,dtype in
                       (("soft","float64"),("gas","float64"),("source","float64"),
                        ("truth","float64"),("scored","uint8"))]
        self.inputs.extend([stack(masks,2,"uint8"),torch.as_tensor(lengths,device="cuda")])

    def run(self, params, frames=False):
        pars = torch.as_tensor(np.ascontiguousarray(params, dtype=np.float64), device="cuda")
        P, C, G, slots = pars.shape
        assert (P,G,slots) == (self.periods,2,4)
        shape = (self.heats,P,C,4,2)
        loss = torch.empty(shape,device="cuda",dtype=torch.float64)
        pred = torch.empty((*shape,self.width) if frames else 1,device="cuda",dtype=torch.float64)
        self.kernel.launch([*self.inputs,pars,loss,pred],(self.heats,P,C,self.width,int(frames)),loss.numel())
        return loss.cpu().numpy(), pred.cpu().numpy() if frames else None
