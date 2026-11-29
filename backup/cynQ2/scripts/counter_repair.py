import numpy as np


def repair_counter_reversals(y, flagged):
    """Reconsider at most two consecutive internal readings at each backward step.

    Keep the candidate which leaves the most coherent trend among untouched neighbors.
    Flagged readings are treated as missing. Segment endpoints are never replaced.
    """
    y = np.asarray(y, dtype=float)
    flagged = np.asarray(flagged, dtype=bool).copy()
    idx = np.arange(len(y))
    result = np.interp(idx, idx[~flagged], y[~flagged])
    for _ in range(len(y)):
        reversal = np.flatnonzero(np.diff(result) < -1e-9)
        if not len(reversal):
            return result, flagged
        i = int(reversal[0])
        # An existing mask can create a decreasing interpolant between distant anchors.
        if flagged[i] or flagged[i+1]:
            raise ValueError("Counter reversal overlaps an unresolved gap")
        lo, hi = max(0, i-8), min(len(y)-1, i+9)
        pos = idx[lo:hi+1]
        neighbors = pos[(~flagged[pos]) & ((pos < i-2) | (pos > i+3))]
        if len(neighbors) < 4:
            raise ValueError("Insufficient evidence for a counter reversal near a boundary")
        slopes = [(y[b]-y[a])/(b-a) for a in neighbors for b in neighbors if b>a]
        slope = np.median(slopes)
        origin = np.median(y[neighbors] - slope * (neighbors - i))
        trend = origin + slope*(pos-i)
        noise = np.median(np.abs(y[neighbors] - (origin + slope*(neighbors-i))))
        increments = np.diff(y[neighbors])/np.diff(neighbors)
        positive = increments[increments > 0]
        tolerance = max(.1, 2.5*noise, .55*np.median(positive) if len(positive) else .1)
        candidates = []
        for width in (1,2):
            for start in range(i-width+1, i+2):
                end = start+width
                if start <= 0 or end >= len(y) or np.any(flagged[start-1:end+1]):
                    continue
                if result[end] < result[start-1] - 1e-9:
                    continue
                retained = ~flagged[pos] & ((pos<start)|(pos>=end))
                if np.min(np.diff(result[pos[retained]])) < -1e-9:
                    continue
                rss = np.sum((result[pos[retained]]-trend[retained])**2)
                score = rss + width*tolerance**2
                candidates.append((score,width,start,end))
        if not candidates:
            raise ValueError("No local one- or two-reading repair restores the counter")
        _, _, start, end = min(candidates)
        flagged[start:end] = True
        result[start:end] = np.interp(idx[start:end], [start-1,end], [y[start-1],y[end]])
    raise RuntimeError("Counter repair did not converge")
