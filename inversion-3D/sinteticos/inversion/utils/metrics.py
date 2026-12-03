import numpy as np

def relative_l2(pred, obs):
    pred = np.asarray(pred, dtype=float)
    obs = np.asarray(obs, dtype=float)
    return float(
        np.linalg.norm(pred - obs)
        / max(np.linalg.norm(obs), np.finfo(float).eps)
    )

def rpe_percent(pred, obs):
    return 100.0 * relative_l2(pred, obs)

def correlation(a, b):
    a = np.asarray(a, dtype=float).reshape(-1)
    b = np.asarray(b, dtype=float).reshape(-1)

    if np.std(a) == 0.0 or np.std(b) == 0.0:
        return float("nan")

    return float(
        np.corrcoef(a, b)[0, 1]
    )
