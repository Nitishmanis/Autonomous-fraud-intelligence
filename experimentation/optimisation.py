"""Bounded Optuna hyperparameter optimization for controlled experimentation."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import optuna
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)
logger = logging.getLogger(__name__)


def run_bounded_optuna_xgb(
    X_train: Any,
    y_train: np.ndarray,
    X_val: Any,
    y_val: np.ndarray,
    n_trials: int = 8,
    timeout_sec: int = 45,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Run a fast CPU-bounded Optuna search over approved XGBoost hyperparameters."""
    pos_count = int((y_train == 1).sum())
    neg_count = int((y_train == 0).sum())
    base_spw = float(neg_count / max(pos_count, 1))

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 120, 400),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "min_child_weight": trial.suggest_int("min_child_weight", 2, 15),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.01, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 10.0, log=True),
            "scale_pos_weight": base_spw
            * trial.suggest_float("scale_pos_weight_multiplier", 0.8, 2.5),
            "eval_metric": "aucpr",
            "tree_method": "hist",
            "random_state": random_seed,
            "n_jobs": -1,
            "early_stopping_rounds": 25,
        }
        model = XGBClassifier(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        probs = model.predict_proba(X_val)[:, 1]
        if len(np.unique(y_val)) < 2:
            return 0.0
        return float(average_precision_score(y_val, probs))

    sampler = optuna.samplers.TPESampler(seed=random_seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, timeout=timeout_sec)

    best = dict(study.best_params)
    logger.info("Optuna completed %d trials | best val PR-AUC=%.5f", len(study.trials), study.best_value)
    return {
        "best_params": best,
        "best_val_pr_auc": round(float(study.best_value), 6),
        "trials_completed": len(study.trials),
    }
