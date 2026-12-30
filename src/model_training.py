
import gc
import time

import numpy as np
from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor
)

from threadpoolctl import threadpool_limits
from tensorflow import keras

import preprocessing as prep


# Initial model configurations
DEFAULTS = {
    "RF": {
        "n_estimators": 150,
        "max_depth": 6,
        "min_samples_leaf": 200,
        "max_features": 0.5,
        "max_samples": 0.5
    },

    "GB": {
        "learning_rate": 0.05,
        "max_iter": 200,
        "max_depth": 3,
        "min_samples_leaf": 200,
        "l2_regularization": 1.0
    },

    "LSTM": {
        "units": 32,
        "learning_rate": 0.001,
        "dropout": 0.0,
        "batch_size": 1024
    }
}


def build_model(family, settings, shape, seed=42):

    if family == "RF":

        return RandomForestRegressor(
            **settings,
            bootstrap=True,
            random_state=seed,
            n_jobs=4
        )

    if family == "GB":

        return HistGradientBoostingRegressor(
            **settings,
            loss="squared_error",
            early_stopping=False,
            random_state=seed
        )

    if family == "LSTM":

        keras.utils.set_random_seed(seed)

        model = keras.Sequential([
            keras.layers.Input(shape=shape),

            keras.layers.LSTM(
                settings["units"],
                dropout=settings["dropout"],
                recurrent_dropout=0.0
            ),

            keras.layers.Dense(1)
        ])

        model.compile(
            optimizer=keras.optimizers.Adam(
                learning_rate=settings["learning_rate"]
            ),
            loss="mse"
        )

        return model

    raise ValueError(f"Unknown family: {family}")


def fit_model(
    family, matrix, y_all, fit_ids,
    origin_dates, target_dates, calendar,
    cutoff, settings=None, window=21,
    seed=42, max_epochs=30, fixed_epochs=None
):

    start_time = time.perf_counter()

    settings = dict(
        DEFAULTS[family] if settings is None else settings
    )

    fit_ids = np.asarray(fit_ids, dtype=np.int64)
    cutoff = np.datetime64(cutoff)

    assert len(fit_ids) > 0
    assert np.unique(fit_ids).size == len(fit_ids)
    assert (target_dates[fit_ids] < cutoff).all()

    info = {
        "family": family,
        "settings": settings,
        "fit_rows": len(fit_ids),
        "seed": seed,
        "cutoff": str(cutoff),
        "best_epoch": None
    }

    # Select LSTM epoch count using an internal temporal split
    if family == "LSTM" and fixed_epochs is None:

        eligible_dates = calendar[
            (calendar >= np.datetime64("2012-01-01"))
            & (calendar < cutoff)
        ]

        assert len(eligible_dates) > 126

        stop_start = eligible_dates[-126]

        gradient_ids = fit_ids[
            target_dates[fit_ids] < stop_start
        ]

        stopping_ids = fit_ids[
            origin_dates[fit_ids] >= stop_start
        ]

        assert len(gradient_ids) > 0
        assert len(stopping_ids) > 0

        assert np.intersect1d(
            gradient_ids, stopping_ids
        ).size == 0

        X_g = prep.assemble_windows(
            matrix, gradient_ids, window
        )

        y_g = y_all[gradient_ids]

        inner_params = prep.fit_preprocessor(X_g, y_g)

        X_g = prep.transform_features(
            X_g, inner_params, neural=True
        )

        X_s = prep.transform_features(
            prep.assemble_windows(matrix, stopping_ids, window),
            inner_params,
            neural=True
        )

        z_g = prep.transform_target(y_g, inner_params)

        z_s = prep.transform_target(
            y_all[stopping_ids], inner_params
        )

        keras.backend.clear_session()

        probe = build_model(
            family, settings, X_g.shape[1:], seed
        )

        callback = keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            min_delta=0,
            restore_best_weights=True
        )

        history = probe.fit(
            X_g, z_g,
            validation_data=(X_s, z_s),
            epochs=max_epochs,
            batch_size=settings["batch_size"],
            callbacks=[callback],
            verbose=0
        )

        losses = np.asarray(history.history["val_loss"])

        assert np.isfinite(losses).all()

        fixed_epochs = int(np.argmin(losses) + 1)

        info.update({
            "gradient_rows": len(gradient_ids),
            "stopping_rows": len(stopping_ids),
            "stopping_start": str(stop_start),
            "executed_epochs": len(losses),
            "best_epoch": fixed_epochs,
            "validation_loss": losses.tolist()
        })

        del probe, X_g, X_s, z_g, z_s
        keras.backend.clear_session()
        gc.collect()

    # Fit preprocessing on all permitted outer fitting rows
    X = prep.assemble_windows(matrix, fit_ids, window)
    y = y_all[fit_ids]

    params = prep.fit_preprocessor(X, y)

    # Final outer-fold model fit
    if family == "LSTM":

        assert fixed_epochs is not None and fixed_epochs > 0

        keras.backend.clear_session()

        model = build_model(
            family, settings, X.shape[1:], seed
        )

        X = prep.transform_features(
            X, params, neural=True
        )

        z = prep.transform_target(y, params)

        model.fit(
            X, z,
            epochs=fixed_epochs,
            batch_size=settings["batch_size"],
            verbose=0
        )

        info["best_epoch"] = int(fixed_epochs)
        info["parameters"] = int(model.count_params())

        del z

    else:

        model = build_model(
            family, settings, X.shape[1:], seed
        )

        X = prep.flatten_windows(
            prep.transform_features(X, params)
        )

        with threadpool_limits(limits=4):
            model.fit(X, y)

    del X
    gc.collect()

    info["fit_seconds"] = time.perf_counter() - start_time

    return model, params, info


def predict_model(
    family, model, params, matrix,
    ids, window=21, chunk_size=16384
):

    ids = np.asarray(ids, dtype=np.int64)

    predictions = []

    for start in range(0, len(ids), chunk_size):

        batch_ids = ids[start:start + chunk_size]

        X = prep.assemble_windows(
            matrix, batch_ids, window
        )

        if family == "LSTM":

            X = prep.transform_features(
                X, params, neural=True
            )

            z_hat = model.predict(
                X, batch_size=1024, verbose=0
            ).reshape(-1)

            pred = prep.inverse_target(z_hat, params)

        else:

            X = prep.flatten_windows(
                prep.transform_features(X, params)
            )

            with threadpool_limits(limits=4):
                pred = model.predict(X)

        predictions.append(
            np.asarray(pred, dtype=np.float64)
        )

    result = np.concatenate(predictions)

    assert len(result) == len(ids)
    assert np.isfinite(result).all()

    return result
