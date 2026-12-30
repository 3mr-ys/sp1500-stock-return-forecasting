
import numpy as np


def evaluate(y, pred, baseline_hm):

    y = np.asarray(y, dtype=np.float64).reshape(-1)
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)

    baseline_hm = np.broadcast_to(
        np.asarray(baseline_hm, dtype=np.float64),
        y.shape
    )

    assert len(y) == len(pred) and len(y) > 0

    assert np.isfinite(y).all()
    assert np.isfinite(pred).all()
    assert np.isfinite(baseline_hm).all()

    errors = y - pred

    sse = np.sum(errors ** 2)
    sse_zero = np.sum(y ** 2)
    sse_hm = np.sum((y - baseline_hm) ** 2)

    return {
        "n": len(y),
        "SSE": float(sse),
        "RMSE": float(np.sqrt(sse / len(y))),
        "MAE": float(np.mean(np.abs(errors))),
        "Skill_ZERO": float(1 - sse / sse_zero)
            if sse_zero > 0 else np.nan,
        "Skill_HM": float(1 - sse / sse_hm)
            if sse_hm > 0 else np.nan
    }
