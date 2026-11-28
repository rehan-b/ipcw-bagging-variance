"""Helper functions for the GBSG2 real-data example (Section 4 of the paper).

Shared by ``real_data.ipynb`` (Fig. 4, Table 5) and ``covariance_analysis.ipynb``
(Fig. 5, Fig. 6).
"""
import os
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lifelines import KaplanMeierFitter
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder
from sksurv.datasets import load_gbsg2

# The bagging classifier and the variance estimators live in ../simulation_study
_SIM_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "simulation_study")
if _SIM_DIR not in sys.path:
    sys.path.insert(0, _SIM_DIR)

from class_DecisionTreeBaggingClassifier import DecisionTreeBaggingClassifier  # noqa: E402

# Prediction horizons (days); chosen such that ~10%, 30%, 50% of IPC weights are zero
TAUS = [745, 1500, 2135]

# Tree / bagging parameters used in the paper (Section 4)
PARAMS_FINAL = {
    "n_estimators": 1000,
    "max_depth": 5,
    "min_samples_split": 5,
    "max_features": "sqrt",
    "random_state": 42,
    "weighted_bootstrapping": True,
}

# Exemplary patients (Table 4). Patient 3 is not reported in the paper.
PATIENTS = pd.DataFrame({
    "horTh":    ["no", "no", "no"],
    "age":      [24, 53, 73],
    "menostat": ["Pre", "Post", "Post"],
    "tsize":    [25, 25, 25],
    "tgrade":   ["II", "II", "II"],
    "pnodes":   [3, 3, 3],
    "progrec":  [32, 32, 32],
    "estrec":   [36, 36, 36],
})


def load_data():
    """Load GBSG2 (shipped with scikit-survival). Returns (data_df, feature_cols)."""
    X, y = load_gbsg2()
    data_df = X.copy()
    data_df["time"] = y["time"].astype(float)
    data_df["event"] = y["cens"].astype(bool)
    return data_df, list(X.columns)


def create_data_with_ipc_weights(tau: float, data: pd.DataFrame) -> pd.DataFrame:
    """Binary outcome at tau and normalised IPC weights (Kaplan-Meier for censoring).

    survived = 0: event by tau, 1: survived beyond tau, 999: censored before tau (weight 0).
    """
    data = data.copy()

    kmf = KaplanMeierFitter()
    kmf.fit(
        np.asarray(data["time"], dtype=float),
        event_observed=np.asarray(1 - data["event"].astype(int), dtype=bool),
    )

    conditions = [
        (data["time"] <= tau) & (data["event"] == 1),  # event by tau
        (data["time"] > tau),                          # survived beyond tau (strict!)
        (data["time"] <= tau) & (data["event"] == 0),  # censored by/before tau
    ]
    choices = [0, 1, 999]
    data["survived"] = np.select(conditions, choices, default=999)

    t = np.asarray(data["time"], dtype=float)
    G_t = kmf.survival_function_at_times(t).values.flatten()
    G_tau = float(kmf.survival_function_at_times(tau).values.flatten()[0])

    eps = 1e-12
    G_t = np.clip(G_t, eps, 1.0)
    G_tau = max(G_tau, eps)

    w_event = 1.0 / G_t
    w_tau = 1.0 / G_tau

    data["weights_ipcw"] = np.where(
        data["survived"] == 1,
        w_tau,
        np.where(data["survived"] == 0, w_event, 0.0),
    )

    s = data["weights_ipcw"].sum()
    if s > 0:
        data["weights_ipcw"] /= s

    return data


def make_preprocessor(df: pd.DataFrame, feature_cols):
    """One-hot encoding of the categorical GBSG2 variables, numeric ones passed through."""
    cat_cols = df[feature_cols].select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = [c for c in feature_cols if c not in cat_cols]

    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

    return ColumnTransformer(
        transformers=[("cat", ohe, cat_cols), ("num", "passthrough", num_cols)],
        remainder="drop",
    )


def feature_names(pre, n_features: int):
    if hasattr(pre, "get_feature_names_out"):
        try:
            return list(pre.get_feature_names_out())
        except Exception:
            pass
    return [f"x{i}" for i in range(n_features)]


def weighted_brier(y_true, p, w):
    return float(np.average((y_true - p) ** 2, weights=w))


def tune_params_for_tau_parallel(
    tau,
    param_grid,
    n_splits=3,
    random_state=42,
    n_jobs=-1,
    verbose=10,
    backend="loky",
    data_df=None,
    feature_cols=None,
):
    """K-fold grid search minimising the IPC-weighted Brier score."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    def eval_one_param(params):
        fold_scores = []
        for tr_idx, va_idx in kf.split(data_df):
            df_tr = data_df.iloc[tr_idx].copy()
            df_va = data_df.iloc[va_idx].copy()

            # approximation: Kaplan-Meier for the censoring distribution is refitted per fold
            df_tr_tau = create_data_with_ipc_weights(tau, df_tr)
            df_va_tau = create_data_with_ipc_weights(tau, df_va)

            pre = make_preprocessor(df_tr_tau, feature_cols)
            X_tr = pre.fit_transform(df_tr_tau[feature_cols])
            X_va = pre.transform(df_va_tau[feature_cols])

            y_tr = df_tr_tau["survived"].astype(int).to_numpy()
            w_tr = df_tr_tau["weights_ipcw"].to_numpy()

            y_va = df_va_tau["survived"].astype(int).to_numpy()
            w_va = df_va_tau["weights_ipcw"].to_numpy()

            model = DecisionTreeBaggingClassifier(params)
            model.fit(X_tr, y_tr, sample_weights=w_tr)

            _, p_va = model.predict_proba(X_va)

            m = (w_va > 0)  # censored before tau (999) has weight 0 -> ignore
            fold_scores.append(weighted_brier(y_va[m], p_va[m], w_va[m]))

        return (params, float(np.mean(fold_scores)), float(np.std(fold_scores)))

    results = Parallel(n_jobs=n_jobs, verbose=verbose, backend=backend)(
        delayed(eval_one_param)(params) for params in param_grid
    )

    results.sort(key=lambda x: x[1])  # smaller Brier score is better
    best_params, best_mean, best_std = results[0]
    return best_params, results
