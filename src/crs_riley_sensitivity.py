"""Prespecified concentration functional-form sensitivities for the CRS model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

import crs_logreg_rigorous_core as core
import crs_riley_collins as riley


class SensitivityTransformer(TransformerMixin, BaseEstimator):
    """Fold-local linear, analyte-slope, or natural-looking cubic spline design."""

    def __init__(
        self,
        *,
        mode: str,
        numeric_feature: str,
        categorical_features: Sequence[str],
        category_universes: dict[str, Sequence[str]],
        analyte_feature: str = "Analyte",
        n_knots: int = 4,
    ) -> None:
        self.mode = mode
        self.numeric_feature = numeric_feature
        self.categorical_features = tuple(categorical_features)
        self.category_universes = category_universes
        self.analyte_feature = analyte_feature
        self.n_knots = n_knots

    def fit(self, X: pd.DataFrame, y: Any = None) -> "SensitivityTransformer":
        frame = self._frame(X)
        log_concentration = np.log10(frame[[self.numeric_feature]].astype(float).to_numpy())
        if self.mode == "linear":
            numeric = log_concentration
            self.numeric_names_ = ["log10_concentration"]
        elif self.mode == "analyte_interaction":
            analytes = [str(value) for value in self.category_universes[self.analyte_feature]]
            indicators = np.column_stack(
                [frame[self.analyte_feature].astype(str).eq(level).to_numpy(float) for level in analytes]
            )
            numeric = indicators * log_concentration
            self.numeric_names_ = [f"log10_concentration_x_{level}" for level in analytes]
        elif self.mode == "spline4":
            self.spline_ = SplineTransformer(
                n_knots=int(self.n_knots),
                degree=3,
                knots="quantile",
                extrapolation="linear",
                include_bias=False,
            )
            numeric = self.spline_.fit_transform(log_concentration)
            self.numeric_names_ = [f"log10_concentration_spline_{i+1}" for i in range(numeric.shape[1])]
        else:
            raise ValueError(self.mode)
        self.scaler_ = StandardScaler().fit(numeric)
        categories = [list(self.category_universes[name]) for name in self.categorical_features]
        self.encoder_ = OneHotEncoder(
            categories=categories,
            drop=None,
            handle_unknown="ignore",
            sparse_output=False,
            dtype=float,
        ).fit(frame.loc[:, list(self.categorical_features)].astype(str))
        self.n_features_in_ = frame.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        frame = self._frame(X)
        log_concentration = np.log10(frame[[self.numeric_feature]].astype(float).to_numpy())
        if self.mode == "linear":
            numeric = log_concentration
        elif self.mode == "analyte_interaction":
            analytes = [str(value) for value in self.category_universes[self.analyte_feature]]
            indicators = np.column_stack(
                [frame[self.analyte_feature].astype(str).eq(level).to_numpy(float) for level in analytes]
            )
            numeric = indicators * log_concentration
        else:
            numeric = self.spline_.transform(log_concentration)
        categorical = self.encoder_.transform(
            frame.loc[:, list(self.categorical_features)].astype(str)
        )
        return np.column_stack([self.scaler_.transform(numeric), categorical])

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        categorical = self.encoder_.get_feature_names_out(list(self.categorical_features))
        return np.asarray([*self.numeric_names_, *categorical.tolist()], dtype=object)

    def _frame(self, X: Any) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Sensitivity models require raw pandas DataFrames")
        required = [self.numeric_feature, *self.categorical_features]
        return X.loc[:, required].copy()


def build_pipeline(
    C: float,
    data: riley.DataBundle,
    protocol: riley.Protocol,
    mode: str,
) -> Pipeline:
    transformer = SensitivityTransformer(
        mode=mode,
        numeric_feature=data.numeric_features[0],
        categorical_features=data.categorical_features,
        category_universes=data.category_universes,
    )
    model = core.make_logistic(
        C,
        solver=protocol.solver,
        tol=protocol.solver_tol,
        max_iter=protocol.solver_max_iter,
        random_state=protocol.seed,
        class_weight=None,
        effective_penalty="l2",
    )
    return Pipeline([("preprocessor", transformer), ("model", model)])


def fit_pipeline(
    X: pd.DataFrame,
    y: np.ndarray,
    C: float,
    data: riley.DataBundle,
    protocol: riley.Protocol,
    mode: str,
) -> Pipeline:
    estimator = build_pipeline(C, data, protocol, mode)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        estimator.fit(X, y)
    model = estimator.named_steps["model"]
    if int(np.max(model.n_iter_)) >= int(model.max_iter):
        raise RuntimeError(f"{mode} fit reached max_iter")
    return estimator


def tune_mode_loso(
    data: riley.DataBundle,
    protocol: riley.Protocol,
    objective: str,
    mode: str,
) -> tuple[float, np.ndarray, pd.DataFrame, Pipeline]:
    X, y, groups = data.X["Training"], data.y["Training"], data.groups
    splits = list(LeaveOneGroupOut().split(X, y, groups))
    score_rows = []
    oof_by_c: dict[float, np.ndarray] = {}
    for C in protocol.c_grid:
        oof = np.full(len(X), np.nan, dtype=float)
        for train, test in splits:
            estimator = fit_pipeline(
                X.iloc[train].reset_index(drop=True), y[train], float(C), data, protocol, mode
            )
            oof[test] = estimator.predict_proba(X.iloc[test])[:, 1]
        if objective == "average_precision":
            score = average_precision_score(y, oof)
        elif objective == "roc_auc":
            score = roc_auc_score(y, oof)
        else:
            raise ValueError(objective)
        score_rows.append({"Mode": mode, "C": float(C), "Score": float(score), "Objective": objective})
        oof_by_c[float(C)] = oof
    scores = pd.DataFrame(score_rows)
    maximum = scores["Score"].max()
    selected_c = float(scores.loc[np.isclose(scores["Score"], maximum, atol=1e-12, rtol=0), "C"].min())
    scores["Selected"] = scores["C"].eq(selected_c)
    final = fit_pipeline(X, y, selected_c, data, protocol, mode)
    return selected_c, oof_by_c[selected_c], scores, final


def run_functional_form_sensitivity(
    data: riley.DataBundle,
    protocol: riley.Protocol,
    objective: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare additive, analyte-specific slope, and four-knot spline models."""

    modes = ("linear", "analyte_interaction", "spline4")
    fitted: dict[str, Pipeline] = {}
    oof: dict[str, np.ndarray] = {}
    selected: dict[str, float] = {}
    score_tables = []
    y = data.y["Training"]
    for mode in modes:
        C, probability, scores, estimator = tune_mode_loso(data, protocol, objective, mode)
        selected[mode], oof[mode], fitted[mode] = C, probability, estimator
        score_tables.append(scores)

    performance_rows = []
    for mode in modes:
        probability = oof[mode]
        performance_rows.append(
            {
                "Mode": mode,
                "Selected_C": selected[mode],
                "ROC_AUC": float(roc_auc_score(y, probability)),
                "PR_AUC": float(average_precision_score(y, probability)),
                "Brier_Score": float(brier_score_loss(y, probability)),
                "Log_Loss": float(log_loss(y, probability, labels=[0, 1])),
            }
        )

    study_rows = []
    for study in pd.unique(data.groups):
        mask = data.groups == study
        for mode in modes:
            values = oof[mode][mask]
            outcomes = y[mask]
            study_rows.append(
                {
                    "Study_ID": str(study),
                    "Mode": mode,
                    "N": int(mask.sum()),
                    "Positive_N": int(outcomes.sum()),
                    "Log_Loss": float(log_loss(outcomes, values, labels=[0, 1])),
                    "Brier_Score": float(brier_score_loss(outcomes, values)),
                    "Delta_Log_Loss_vs_Linear": float(
                        log_loss(outcomes, values, labels=[0, 1])
                        - log_loss(outcomes, oof["linear"][mask], labels=[0, 1])
                    ),
                }
            )

    base: dict[str, Any] = {}
    for feature in data.numeric_features:
        base[feature] = float(10 ** np.median(np.log10(data.X["Training"][feature].astype(float))))
    for feature in data.categorical_features:
        reference = riley.REPORTING_REFERENCES.get(feature)
        base[feature] = reference if reference in data.category_universes[feature] else data.X["Training"][feature].mode().iloc[0]
    curve_rows = []
    for analyte in data.category_universes["Analyte"]:
        support = data.X["Training"].loc[data.X["Training"]["Analyte"].eq(analyte), data.numeric_features[0]].astype(float)
        grid = np.geomspace(float(support.quantile(0.05)), float(support.quantile(0.95)), 100)
        frame = pd.DataFrame([base] * len(grid)).loc[:, data.input_features]
        frame[data.numeric_features[0]] = grid
        frame["Analyte"] = analyte
        for mode in modes:
            probability = fitted[mode].predict_proba(frame)[:, 1]
            for concentration, value in zip(grid, probability):
                curve_rows.append(
                    {
                        "Mode": mode,
                        "Analyte": analyte,
                        "Analyte_Conc": float(concentration),
                        "Predicted_Probability": float(value),
                        "Support_Quantile_Lower": float(support.quantile(0.05)),
                        "Support_Quantile_Upper": float(support.quantile(0.95)),
                    }
                )
    return (
        pd.DataFrame(performance_rows),
        pd.DataFrame(study_rows),
        pd.DataFrame(curve_rows),
        pd.concat(score_tables, ignore_index=True),
    )


__all__ = ["run_functional_form_sensitivity"]
