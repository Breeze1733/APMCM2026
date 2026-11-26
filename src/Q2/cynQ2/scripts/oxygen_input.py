"""Read the sequence and last three BIFF12 columns in the supplied one-sheet files."""
from pathlib import Path
import hashlib
import re
import struct
from zipfile import ZipFile

import numpy as np
import pandas as pd

HEAT1_CORRECTED_SHA256 = "8c73aaefadb9c8d8c3f83b193d9b4583dcfdfb239446c69b7eacd4120820783c"

def records(buf):
    offset = 0
    while offset < len(buf):
        kind = buf[offset]
        offset += 1
        if kind & 128:
            kind = (kind & 127) + (buf[offset] << 7)
            offset += 1
        size = 0
        shift = 0
        while True:
            byte = buf[offset]
            offset += 1
            size += (byte & 127) << shift
            if byte < 128:
                break
            shift += 7
        yield kind, offset, size
        offset += size


def read_sheet(path):
    with ZipFile(path) as z:
        members = [name for name in z.namelist() if re.fullmatch(r'xl/worksheets/sheet\d+\.bin',name)]
        if len(members) != 1:
            raise ValueError(f'Expected one sheet in {path}')
        buf = z.read(members[0])
        sst = z.read('xl/sharedStrings.bin')
    strings = []
    for kind, pos, _ in records(sst):
        if kind == 19:
            length, = struct.unpack_from('<I',sst,pos+1)
            strings.append(sst[pos+5:pos+5+2*length].decode('utf-16le'))
    headers = {}
    active = False
    for kind, pos, _ in records(buf):
        if kind == 148:
            r0, r1, c0, c1 = struct.unpack_from('<IIII',buf,pos)
            if (r0,c0,c1) != (0,0,2050):
                raise ValueError('Unexpected dimensions')
            data = np.full((r1+1,4),np.nan)
            cols = {0:0,c1-2:1,c1-1:2,c1:3}
        elif kind == 145:
            active = True
        elif kind == 146:
            break
        elif active:
            if kind == 0:
                row, = struct.unpack_from('<I',buf,pos)
                continue
            col, = struct.unpack_from('<I',buf,pos)
            if col not in cols:
                continue
            j = cols[col]
            if kind == 7 and row == 0:
                idx, = struct.unpack_from('<I',buf,pos+8)
                headers[j] = strings[idx].strip()
            elif kind == 5:
                data[row,j], = struct.unpack_from('<d',buf,pos+8)
            elif kind == 2:
                rk, = struct.unpack_from('<I',buf,pos+8)
                if rk & 2:
                    value = (rk if rk < 2**31 else rk-2**32) >> 2
                else:
                    value, = struct.unpack('<d',struct.pack('<II',0,rk & 0xfffffffc))
                data[row,j] = value/100 if rk & 1 else value
            elif kind != 1:
                raise ValueError(f'Unsupported cell in {path} r{row} c{col}')
    names = [{'Sequence','序列','序列Sequence'},{'Cumulative oxygen consumption','累积耗氧量','YQXH'},
             {'CO₂ concentration','CO2浓度'},{'CO concentration','CO浓度'}]
    if any(headers.get(j) not in valid for j,valid in enumerate(names)):
        raise ValueError(f'Unexpected headers in {path}: {headers}')
    data = data[1:]
    data = data[~np.isnan(data).all(axis=1)]
    if not np.array_equal(data[:,0],np.arange(1,len(data)+1)):
        raise ValueError(f'Sequence gap or duplicate in {path}')
    return data,headers


def extract(folder, out):
    files = {}
    for path in folder.rglob('Attachment *.xlsb'):
        m = re.fullmatch(r'Attachment (\d+)\. Heat No\. (\w+)\.xlsb',path.name)
        if m:
            n = int(m[1])
            if n in files:
                raise ValueError(f'Duplicate attachment {n}')
            files[n] = (m[2],path)
    if set(files) - {1} != set(range(2,11)):
        raise ValueError('Expected English-named attachments 2 through 10')
    candidates = list(folder.rglob('附件1.炉号-6B03205.xlsb'))
    if 1 in files:
        candidates.append(files[1][1])
    corrected = [p for p in candidates
                 if hashlib.sha256(p.read_bytes()).hexdigest() == HEAT1_CORRECTED_SHA256]
    if not corrected:
        raise ValueError('Missing the official corrected attachment for heat 6B03205 (checked SHA-256)')
    original_info = files.get(1)
    if original_info and original_info[1] in corrected:
        original_info = None
    files[1] = ('6B03205',corrected[0])
    rows = []
    manifests = []
    for n,(heat,path) in sorted(files.items()):
        values,header = read_sheet(path)
        if n == 1:
            if not np.allclose(values[[0,499,500,1299],2:],
                               [[0.07,0.0],[18.71,31.96],[18.71,31.96],[12.64,42.14]]):
                raise ValueError('Attachment 1 failed correction/Table 1 cross-check')
        if n == 1 and original_info:
            old_path = original_info[1]
            original, _ = read_sheet(old_path)
            if not np.array_equal(values[:,:2], original[:,:2]) or np.any(original[:,2:] != 0):
                raise ValueError('Unexpected values in superseded attachment 1')
            manifests.append(dict(attachment=n,heat=heat,file=old_path.name,used=False,
                             sha256=hashlib.sha256(old_path.read_bytes()).hexdigest(),rows=len(original),
                             oxygen_min=original[:,1].min(),oxygen_max=original[:,1].max(),
                             co2_min=0.,co2_max=0.,co_min=0.,co_max=0.))
        frame=pd.DataFrame(dict(heat=heat,attachment=n,t=(values[:,0]-1)*0.5,
                           oxygen_raw=values[:,1],co2_raw=values[:,2],co_raw=values[:,3]))
        rows.append(frame)
        manifests.append(dict(attachment=n,heat=heat,file=path.name,used=True,rows=len(frame),
                         sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         oxygen_min=frame.oxygen_raw.min(),oxygen_max=frame.oxygen_raw.max(),
                         co2_min=frame.co2_raw.min(),co2_max=frame.co2_raw.max(),
                         co_min=frame.co_raw.min(),co_max=frame.co_raw.max(),
                         column_labels=' | '.join(header[j] for j in range(4))))
    pd.DataFrame(manifests).to_csv(out/'sources.csv',index=False,encoding='utf-8-sig')
    raw=pd.concat(rows,ignore_index=True)
    raw.to_csv(out/'raw.csv',index=False)
    return raw
