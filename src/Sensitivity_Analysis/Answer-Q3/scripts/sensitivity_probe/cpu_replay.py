"""Replay independent observer trajectories in parallel using FP64 arithmetic."""

import math

import numpy as np
from numba import njit, prange


@njit(parallel=True, error_model="numpy")
def _replay(soft, gas, source, truth, scored, valid, lengths, params, frames):
    periods, candidates = params.shape[:2]
    width = soft.shape[1]
    lanes = len(lengths) * periods * candidates * 8
    loss = np.empty(lanes, dtype=np.float64)
    predictions = np.full((lanes, width) if frames else (0, 0), np.nan)
    for lane in prange(lanes):
        g = lane % 2
        phase = lane // 2 % 4
        candidate = lane // 8 % candidates
        period = lane // (8 * candidates) % periods
        heat = lane // (8 * candidates * periods)
        first, second, eps, family = params[period, candidate, g]
        ou = family != 0
        decay = math.exp(-0.5 / (first if ou else second))
        prior = second * first / 2 if ou else 0.
        variance, bias, total = prior, 0., 0.
        last, count = -1, 0
        for k in range(lengths[heat]):
            bias *= decay
            if ou:
                variance = decay * decay * variance + (1. - decay * decay) * prior
            if valid[heat, period, phase, k]:
                j = source[heat, k]
                i = int(j)
                previous = soft[heat, i, g]
                old = previous + (j - i) * (soft[heat, min(i + 1, k), g] - previous)
                if ou:
                    gain = variance / (1. + variance)
                    variance *= 1. - gain
                else:
                    gain = -math.expm1(-.5 * (k - last) / first)
                bias += gain * (gas[heat, k, g] - old - bias)
                last = k
            x = soft[heat, k, g]
            scale = x / (x + eps) if eps else 1.
            prediction = np.fmax(0., x + scale * bias)
            if frames:
                predictions[lane, k] = prediction
            if scored[heat, k]:
                total += abs(prediction - truth[heat, k, g])
                count += 1
        loss[lane] = total / count
    return loss, predictions


class Batch:
    """Pack contexts and their update masks once for repeated parameter trials."""

    def __init__(self, contexts, masks):
        lengths = np.array([len(ctx["soft"]) for ctx in contexts], dtype=np.int64)
        self.width = int(lengths.max())
        self.heats = len(lengths)
        self.periods = masks[0].shape[0]

        def pad(arrays, dtype):
            shape = (*arrays[0].shape[:-1], self.width)
            result = np.zeros((self.heats, *shape), dtype=dtype)
            for i, array in enumerate(arrays):
                result[i, ..., :array.shape[-1]] = array
            return result

        self.inputs = [
            np.ascontiguousarray(pad([ctx[key].T for ctx in contexts], np.float64).transpose(0, 2, 1))
            for key in ("soft", "gas", "truth")
        ]
        soft, gas, truth = self.inputs
        self.inputs = (
            soft, gas, pad([ctx["source"] for ctx in contexts], np.float64),
            truth, pad([ctx["scored"] for ctx in contexts], np.bool_),
            pad(masks, np.bool_), lengths,
        )

    def run(self, params, frames=False):
        params = np.ascontiguousarray(params, dtype=np.float64)
        periods, candidates, gases, slots = params.shape
        if (periods, gases, slots) != (self.periods, 2, 4):
            raise ValueError("Expected parameters shaped (period, candidate, 2, 4).")
        shape = (self.heats, periods, candidates, 4, 2)
        loss, predictions = _replay(*self.inputs, params, frames)
        return loss.reshape(shape), predictions.reshape((*shape, self.width)) if frames else None
