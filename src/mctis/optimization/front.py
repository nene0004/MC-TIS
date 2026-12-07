import numpy as np

def nondominated_2d_fast(F, keys=None):
    """Deterministic O(N log N) 2D Pareto mask for large archives.

    Minimization in both objectives.  Points are sorted by (F1, F2, key) and a
    point survives only if its F2 is strictly below the best F2 seen so far.
    This is exactly the strict 2D dominance definition for distinct objective
    pairs; identical (F1,F2) duplicates are collapsed to their first key, which
    is what a front-selection rule can distinguish anyway.  The returned mask is
    in the original row order.
    """
    F=np.asarray(F,float)
    if F.ndim!=2 or F.shape[1]!=2: raise ValueError("Two-objective matrix required")
    n=len(F)
    if n==0: return np.zeros(0,bool)
    if not np.isfinite(F).all(): raise ValueError("Finite objectives required")
    if keys is None:
        keys=np.asarray([str(i) for i in range(n)])
    else:
        keys=np.asarray([str(k) for k in keys])
        if keys.shape!=(n,): raise ValueError("Key length mismatch")
    order=sorted(range(n), key=lambda i:(F[i,0],F[i,1],keys[i]))
    mask=np.zeros(n,bool)
    best=np.inf
    for i in order:
        if F[i,1] < best:
            mask[i]=True
            best=F[i,1]
    return mask

def _front(rows, mask):
    idx = np.flatnonzero(mask)
    if not len(idx):
        return idx
    F = np.column_stack([rows["F1"][idx], rows["F2"][idx]])
    keys = [rows["keys"][i] for i in idx]
    keep = nondominated_2d_fast(F, keys)
    return np.asarray(sorted(idx[keep], key=lambda i: (rows["F1"][i], rows["F2"][i], rows["keys"][i])))

def _knee(rows, idx):
    """Frozen fixed-endpoint chord rule, identical to optimization.representatives.

    The candidate set is a subset of an already non-dominated front, so the
    O(N^2) re-check inside ``representatives`` is redundant; the chord-distance
    arithmetic below is the same expression on the same F1-sorted points.
    """
    if len(idx) == 0:
        return None
    order = sorted(idx, key=lambda i: (rows["F1"][i], rows["F2"][i], rows["keys"][i]))
    F = np.column_stack([rows["F1"][order], rows["F2"][order]])
    a, b = F[0], F[-1]
    d = b - a
    norm = float(np.linalg.norm(d))
    if norm == 0.0:
        return int(order[0])
    distance = np.abs(d[0] * (a[1] - F[:, 1]) - (a[0] - F[:, 0]) * d[1]) / norm
    pick = int(np.argmax(distance))
    return int(order[pick])
