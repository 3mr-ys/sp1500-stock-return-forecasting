
import numpy as np


def assemble_windows(matrix, ids, window=21):

    ids = np.asarray(ids, dtype=np.int64)
    offsets = np.arange(-window + 1, 1)

    indices = ids[:, None] + offsets[None, :]

    assert (indices >= 0).all()
    assert (indices < len(matrix)).all()

    X = matrix[indices]

    assert np.isfinite(X).all()

    return X.astype(np.float32, copy=False)


def fit_preprocessor(X, y):

    assert X.ndim == 3
    assert np.isfinite(X).all()
    assert np.isfinite(y).all()

    lower = []
    upper = []
    means = []
    stds = []
    constant_channels = []

    # Estimate transformations separately for each channel
    for j in range(X.shape[-1]):

        channel = X[:, :, j].reshape(-1)

        lo, hi = np.quantile(channel, [0.005, 0.995])

        clipped = np.clip(channel, lo, hi)

        mu = clipped.mean(dtype=np.float64)
        sigma = clipped.std(dtype=np.float64)

        if sigma == 0:
            sigma = 1.0
            constant_channels.append(j)

        lower.append(float(lo))
        upper.append(float(hi))
        means.append(float(mu))
        stds.append(float(sigma))

    y_mean = float(np.mean(y))
    y_std = float(np.std(y))

    assert np.isfinite(y_std) and y_std > 0

    return {
        "lower": lower,
        "upper": upper,
        "mean": means,
        "std": stds,
        "constant_channels": constant_channels,
        "y_mean": y_mean,
        "y_std": y_std
    }


def transform_features(X, params, neural=False):

    lower = np.asarray(params["lower"], dtype=np.float32)
    upper = np.asarray(params["upper"], dtype=np.float32)

    X = np.clip(X, lower, upper)

    if neural:

        mean = np.asarray(params["mean"], dtype=np.float32)
        std = np.asarray(params["std"], dtype=np.float32)

        X -= mean
        X /= std

    assert np.isfinite(X).all()

    return X.astype(np.float32, copy=False)


def transform_target(y, params):

    return (
        (y - params["y_mean"]) / params["y_std"]
    ).astype(np.float32)


def inverse_target(z, params):

    return (
        np.asarray(z, dtype=np.float64)
        * params["y_std"]
        + params["y_mean"]
    )


def flatten_windows(X):

    return X.reshape(len(X), -1)

