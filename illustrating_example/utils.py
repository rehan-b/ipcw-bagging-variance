"""Helpers for the illustrating example of Appendix A.1 (Wager et al. step function)."""
import numpy as np
from typing import Tuple, Dict
from sklearn.tree import DecisionTreeRegressor
import matplotlib.pyplot as plt
import pandas as pd
import os


def step_function(x):
    y_true = np.piecewise(
        x,
        [
            x < 0.35,
            (x >= 0.35) & (x < 0.45),
            (x >= 0.45) & (x < 0.55),
            (x >= 0.55) & (x < 0.65),
            x >= 0.65,
        ],
        [0.0, 0.7, 1.4, 0.7, 0.0],
    )
    return y_true


def generate_response(  x_train: np.ndarray, 
                        loc = 0,
                        var=0.25,
                        seed: int = None):

    rng = np.random.default_rng(seed)
    n_x = x_train.shape[0]

    noise = rng.normal(loc=loc, scale=np.sqrt(var), size=n_x)
    y_true = step_function(x_train)
    y_train = y_true + noise

    return y_train


def create_bootstrap_indices_and_Nbi(
    n: int, B: int, seed: int = None,weighted_boot_samples: bool=True, boot_weights: np.ndarray = None
):
    if weighted_boot_samples == False:
        rng = np.random.default_rng(seed)
        boot_indices = rng.choice(np.arange(n), size=(B, n), replace=True)
        boot_counts = np.apply_along_axis(
            lambda x: np.bincount(x, minlength=n), axis=1, arr=boot_indices
        )
        return boot_indices, boot_counts

    else:
        rng = np.random.default_rng(seed)
        boot_indices = rng.choice(np.arange(n), size=(B, n), p=boot_weights, replace=True)
        boot_counts = np.apply_along_axis(
            lambda x: np.bincount(x, minlength=n), axis=1, arr=boot_indices
        )
        return boot_indices, boot_counts


def bagging_decision_trees(
    x_train: np.ndarray,
    y_train: np.ndarray,
    new_data: np.ndarray,
    B: int,
    dt_args: Dict,
    seed: int = None,
    weighted_boot_samples: bool = True,
    boot_weights: np.ndarray = None,
):
    n = x_train.shape[0]
    n_pred = new_data.shape[0]
    tree_predictions_b = np.zeros(shape=(B, n_pred))
    indices_list, N_bi = create_bootstrap_indices_and_Nbi(
        n=n, B=B, seed=seed,weighted_boot_samples=weighted_boot_samples, boot_weights=boot_weights
    )

    x_reshaped = x_train.reshape(-1, 1)
    new_data_reshaped = new_data.reshape(-1, 1)

    for b in range(B):
        tree_model = DecisionTreeRegressor(**dt_args)
        tree_model.fit(x_reshaped[indices_list[b]], y_train[indices_list[b]])
        tree_predictions_b[b] = tree_model.predict(new_data_reshaped)

    return tree_predictions_b, N_bi


def ij_variance( N_bi: np.ndarray, T_N_b: np.ndarray):

    B, n = N_bi.shape
    T_N_b_mean = np.mean(T_N_b, axis=0)

    cov_i = ((N_bi - 1).T @ (T_N_b - T_N_b_mean)) / B
    cov_i_hoch2 = cov_i**2
    biased_var_estimate = np.sum(cov_i_hoch2, axis=0)

    bias_correction = (n  / B) * np.var(T_N_b, axis=0, ddof=1)
    return biased_var_estimate, bias_correction




def simulate_bagging_and_variance(
    n: int,
    B: int,
    new_data: np.ndarray,
    simulation_index: int,
    seed: int,
    dt_args: Dict,
    weighted_boot_samples: bool = True,
    ij_variance_calc: bool = True,
):
    
    # Seed adjustment
    adjusted_seed = seed + simulation_index
    rng = np.random.default_rng(adjusted_seed)

    # Generate data 
    x_train = rng.uniform(0, 1, n)
    y_train = generate_response(x_train = x_train, seed=adjusted_seed)

    if weighted_boot_samples:
        # data and weights for X
        rng = np.random.default_rng(seed)
        weights = np.zeros(n)
        keep_idx = rng.choice(n, size=n//2, replace=False)
        weights[keep_idx] = rng.random(size=len(keep_idx))
        weights /= weights.sum()
    else:
        weights = np.ones(n) / n

    # Perform bagging
    tree_predictions_b, N_bi = bagging_decision_trees(
        x_train=x_train,
        y_train=y_train,
        new_data=new_data,
        B=B,
        dt_args=dt_args,
        seed=adjusted_seed,
        weighted_boot_samples=weighted_boot_samples,
        boot_weights=weights,
    )
    bl_predictions = tree_predictions_b.mean(axis=0)

    # Calculate the variance
    if ij_variance_calc:
        biased_var_estimate, bias_correction = ij_variance(N_bi=N_bi, T_N_b=tree_predictions_b)
    else:
        biased_var_estimate = np.zeros(n)
        bias_correction = np.zeros(n)

    return bl_predictions, biased_var_estimate, bias_correction
