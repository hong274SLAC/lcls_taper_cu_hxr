import numpy as np

def k_taper(k0=2.55, a=0.05, n=64, split_ix=16, powr=2):
    """
    Build an undulator K taper profile of length n.

    Piecewise:
      i < split_ix:     K[i] = k0
      i >= split_ix:    K[i] = k0 * (1 - a * x^powr), x in [0,1]

    Returns
    -------
    K : np.ndarray, shape (n,)
    """
    n = int(n)
    split_ix = int(split_ix)

    head = np.ones(split_ix, dtype=float)
    tail_len = n - split_ix
    if tail_len > 0:
        x = np.linspace(0.0, 1.0, tail_len, dtype=float)
        tail = 1.0 - float(a) * (x ** float(powr))
        profile = np.hstack([head, tail])
    else:
        profile = head

    return profile * float(k0)

def k_profile_to_segments_2(K_profile, n_segments):
    """
    Convert a fine K(z) profile into per-segment values with TWO endpoints:
      - Kact   : K at beginning of each undulator segment (Ki)
      - DSKact : K at end of each undulator segment (Kt)
    """
    K = np.asarray(K_profile, dtype=float).reshape(-1)
    n = K.size
    n_segments = int(n_segments)

    Kact = np.empty(n_segments, dtype=float)
    DSKact = np.empty(n_segments, dtype=float)

    for j in range(n_segments):
        lo = int(np.floor(j * n / n_segments))
        hi = int(np.floor((j + 1) * n / n_segments))
        if j == n_segments - 1:
            hi = n
        Kact[j] = K[lo]
        DSKact[j] = K[hi - 1]

    return Kact, DSKact