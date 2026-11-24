"""Utilities for study-grouped CRS ridge-logistic analysis.

Preprocessing is fitted within each training fold, and ridge strength is selected
from pooled out-of-fold probabilities. The module is path-free and performs no
file I/O.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
from typing import Any, Callable, Iterable, Mapping, Sequence
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ProbabilityObjective = str | Callable[[np.ndarray, np.ndarray], float]
IndexSplit = tuple[np.ndarray, np.ndarray]


@dataclass
class GroupedSplitPlan:
    splits: list[IndexSplit]
    audit: pd.DataFrame
    requested_n_splits: int
    actual_n_splits: int
    random_state: int


@dataclass
class PooledCSearchResult:
    best_c: float
    best_score: float
    objective_name: str
    score_table: pd.DataFrame
    oof_probabilities: dict[float, np.ndarray]
    prediction_table: pd.DataFrame
    split_plan: GroupedSplitPlan
    fit_audit: pd.DataFrame

    @property
    def selected_C(self) -> float:
        return self.best_c

    @property
    def selected_oof(self) -> np.ndarray:
        return self.oof_probabilities[self.best_c].copy()

    @property
    def fold_audit(self) -> pd.DataFrame:
        return self.split_plan.audit


@dataclass
class RepeatedCSearchResult:
    best_mean_c: float
    one_se_c: float
    objective_name: str
    repeat_score_table: pd.DataFrame
    summary_table: pd.DataFrame
    prediction_table: pd.DataFrame
    fold_audit: pd.DataFrame
    fit_audit: pd.DataFrame
    searches: list[PooledCSearchResult] = field(repr=False)


@dataclass
class NestedCVResult:
    objective_name: str
    predictions: pd.DataFrame
    aggregate_predictions: pd.DataFrame
    repeat_performance: pd.DataFrame
    inner_score_table: pd.DataFrame
    selected_c_table: pd.DataFrame
    c_selection_frequency: pd.DataFrame
    outer_fold_audit: pd.DataFrame
    inner_fold_audit: pd.DataFrame
    fit_audit: pd.DataFrame
    fitted_outer_models: dict[tuple[int, int], Pipeline] = field(
        default_factory=dict, repr=False
    )


@dataclass
class ThresholdResult:
    method: str
    threshold: float
    score: float
    curve_table: pd.DataFrame
    tied_optima: int


@dataclass
class SolverCrosscheckResult:
    primary_model: Pipeline
    secondary_model: Pipeline
    summary: pd.DataFrame
    contrast_comparison: pd.DataFrame


class PositiveLog10Transformer(TransformerMixin, BaseEstimator):
    """Validate positive finite numeric inputs and apply base-10 logarithms."""

    def fit(self, X: Any, y: Any = None) -> "PositiveLog10Transformer":
        values = _numeric_matrix(X)
        self.n_features_in_ = values.shape[1]
        self.feature_names_in_ = np.asarray(
            X.columns
            if hasattr(X, "columns")
            else [f"x{index}" for index in range(values.shape[1])],
            dtype=object,
        )
        self._validate(values)
        return self

    def transform(self, X: Any) -> np.ndarray:
        values = _numeric_matrix(X)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("Numeric width differs from fitted log10 transformer.")
        self._validate(values)
        return np.log10(values)

    def get_feature_names_out(
        self, input_features: Sequence[str] | None = None
    ) -> np.ndarray:
        names = (
            self.feature_names_in_
            if input_features is None
            else np.asarray(input_features, dtype=object)
        )
        if len(names) != self.n_features_in_:
            raise ValueError("input_features has the wrong length.")
        return names.copy()

    @staticmethod
    def _validate(values: np.ndarray) -> None:
        if not np.isfinite(values).all():
            raise ValueError("Numeric inputs must be finite before log10.")
        if (values <= 0).any():
            raise ValueError("Numeric inputs must be strictly positive for log10.")


def _numeric_matrix(values: Any) -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    if matrix.ndim != 2:
        raise ValueError("Expected a one- or two-dimensional numeric matrix.")
    return matrix


def _as_binary_target(y: Any, *, require_both: bool = True) -> np.ndarray:
    values = np.asarray(y).reshape(-1)
    try:
        finite = np.isfinite(values.astype(float))
    except (TypeError, ValueError) as error:
        raise ValueError("Binary target must be numeric 0/1.") from error
    if not finite.all():
        raise ValueError("Target contains non-finite values.")
    unique = set(np.unique(values).tolist())
    if not unique.issubset({0, 1}):
        raise ValueError(f"Binary target must use 0/1; observed {sorted(unique)}.")
    if require_both and unique != {0, 1}:
        raise ValueError("Both outcome classes are required.")
    return values.astype(int, copy=False)


def _as_groups(groups: Any, n_rows: int) -> np.ndarray:
    values = np.asarray(groups, dtype=object).reshape(-1)
    if len(values) != n_rows:
        raise ValueError("groups and target have different lengths.")
    if pd.isna(values).any():
        raise ValueError("Group identifiers cannot be missing.")
    return values.astype(str)


def _require_raw_frame(
    X: Any,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
) -> pd.DataFrame:
    if not isinstance(X, pd.DataFrame):
        raise TypeError("Raw model inputs must be a pandas DataFrame.")
    required = list(numeric_features) + list(categorical_features)
    missing = [column for column in required if column not in X.columns]
    if missing:
        raise KeyError(f"Raw input columns are missing: {missing}")
    result = X.loc[:, required].copy()
    if result.isna().any().any():
        counts = result.isna().sum()
        raise ValueError(f"Raw inputs contain missing values: {counts[counts.gt(0)].to_dict()}")
    return result


def _slice_rows(X: pd.DataFrame, positions: Sequence[int]) -> pd.DataFrame:
    return X.iloc[np.asarray(positions, dtype=int)]


def _one_hot_encoder(
    categories: str | Sequence[Sequence[Any]] = "auto",
) -> OneHotEncoder:
    kwargs: dict[str, Any] = {
        "categories": categories,
        "drop": None,
        "handle_unknown": "ignore",
        "dtype": float,
    }
    try:
        return OneHotEncoder(sparse_output=False, **kwargs)
    except TypeError:  # Support the alternate OneHotEncoder keyword.
        return OneHotEncoder(sparse=False, **kwargs)


def build_symmetric_preprocessor(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    *,
    categorical_categories: Mapping[str, Sequence[Any]] | None = None,
    standardize_log10: bool = True,
) -> ColumnTransformer:
    """Build log10/standardization plus full, symmetric one-hot encoding."""

    numeric = list(numeric_features)
    categorical = list(categorical_features)
    if not numeric:
        raise ValueError("At least one positive numeric feature is required.")
    if len(set(numeric + categorical)) != len(numeric + categorical):
        raise ValueError("Numeric and categorical feature lists must be disjoint.")
    numeric_steps: list[tuple[str, Any]] = [("log10", PositiveLog10Transformer())]
    if standardize_log10:
        numeric_steps.append(("scale", StandardScaler()))
    if categorical_categories is None:
        categories: str | Sequence[Sequence[Any]] = "auto"
    else:
        absent = [name for name in categorical if name not in categorical_categories]
        if absent:
            raise KeyError(f"Category dictionary lacks features: {absent}")
        categories = [list(categorical_categories[name]) for name in categorical]
    transformers: list[tuple[str, Any, list[str]]] = [
        ("numeric", Pipeline(numeric_steps), numeric)
    ]
    if categorical:
        transformers.append(
            ("categorical", _one_hot_encoder(categories), categorical)
        )
    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=False,
    )


def _uses_deprecated_penalty_api() -> bool:
    """Detect the installed LogisticRegression penalty API."""

    default = inspect.signature(LogisticRegression).parameters["penalty"].default
    return default == "deprecated"


def make_logistic(
    C: float,
    *,
    solver: str = "lbfgs",
    tol: float = 1e-8,
    max_iter: int = 10_000,
    random_state: int = 212,
    class_weight: Mapping[int, float] | str | None = None,
    effective_penalty: str = "l2",
) -> LogisticRegression:
    """Create an API-compatible L2 or unpenalized logistic estimator."""

    mode = str(effective_penalty).strip().lower()
    if mode not in {"l2", "none", "unpenalized"}:
        raise ValueError("effective_penalty must be 'l2' or 'none'.")
    unpenalized = mode in {"none", "unpenalized"}
    effective_c = np.inf if unpenalized else float(C)
    if not unpenalized and (not np.isfinite(effective_c) or effective_c <= 0):
        raise ValueError("Finite positive C is required for effective L2.")
    kwargs: dict[str, Any] = {
        "C": effective_c,
        "solver": solver,
        "tol": float(tol),
        "max_iter": int(max_iter),
        "fit_intercept": True,
        "class_weight": class_weight,
        "random_state": int(random_state),
    }
    if _uses_deprecated_penalty_api():
        kwargs["l1_ratio"] = 0.0
    else:
        kwargs["penalty"] = "l2"
    estimator = LogisticRegression(**kwargs)
    estimator._crs_effective_penalty = "none" if unpenalized else "l2"
    return estimator


def build_l2_logistic_pipeline(
    C: float,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    *,
    categorical_categories: Mapping[str, Sequence[Any]] | None = None,
    standardize_log10: bool = True,
    solver: str = "lbfgs",
    tol: float = 1e-8,
    max_iter: int = 10_000,
    random_state: int = 212,
    class_weight: Mapping[int, float] | str | None = None,
) -> Pipeline:
    """Construct the canonical symmetric, explicitly effective-L2 pipeline."""

    preprocessor = build_symmetric_preprocessor(
        numeric_features,
        categorical_features,
        categorical_categories=categorical_categories,
        standardize_log10=standardize_log10,
    )
    model = make_logistic(
        C,
        solver=solver,
        tol=tol,
        max_iter=max_iter,
        random_state=random_state,
        class_weight=class_weight,
        effective_penalty="l2",
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def fit_converged_l2(
    X: pd.DataFrame,
    y: Any,
    C: float,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    **pipeline_kwargs: Any,
) -> Pipeline:
    """Fit the canonical pipeline and promote convergence warnings to errors."""

    raw = _require_raw_frame(X, numeric_features, categorical_features)
    target = _as_binary_target(y)
    if len(raw) != len(target):
        raise ValueError("X and y have different lengths.")
    estimator = build_l2_logistic_pipeline(
        C, numeric_features, categorical_features, **pipeline_kwargs
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        estimator.fit(raw, target)
    model = estimator.named_steps["model"]
    iterations = np.asarray(model.n_iter_, dtype=int)
    if (iterations >= int(model.max_iter)).any():
        raise RuntimeError(
            f"Logistic fit reached max_iter={model.max_iter}: {iterations.tolist()}"
        )
    probability = estimator.predict_proba(raw)[:, 1]
    if not np.isfinite(probability).all():
        raise RuntimeError("Fitted model produced non-finite probabilities.")
    return estimator


def logistic_fit_audit(estimator: Pipeline) -> dict[str, Any]:
    model = estimator.named_steps["model"]
    return {
        "Effective_Penalty": getattr(model, "_crs_effective_penalty", "l2"),
        "Stored_Penalty_Parameter": repr(getattr(model, "penalty", None)),
        "C": float(model.C),
        "Solver": str(model.solver),
        "Tolerance": float(model.tol),
        "Max_Iterations": int(model.max_iter),
        "Iterations": int(np.max(np.asarray(model.n_iter_, dtype=int))),
        "Converged": bool(np.max(model.n_iter_) < int(model.max_iter)),
        "Class_Weight": repr(model.class_weight),
        "Encoded_Features": int(model.coef_.shape[1]),
    }


def fit_pipeline(
    X: pd.DataFrame,
    y: Any,
    C: float,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    *,
    config: Mapping[str, Any] | None = None,
    mode: str = "linear",
    **kwargs: Any,
) -> Pipeline:
    """Compatibility wrapper for resampling/sensitivity modules.

    The rigorous core currently implements the canonical ``linear`` mode.  Dedicated
    adapters add ``analyte_interaction`` and ``spline4`` specifications later rather
    than silently changing the design matrix here.
    """

    if str(mode).strip().lower() != "linear":
        raise NotImplementedError(
            "Core fit_pipeline supports mode='linear'; use the sensitivity adapter "
            "for analyte_interaction or spline4."
        )
    merged = dict(config or {})
    merged.update(kwargs)
    return fit_converged_l2(
        X, y, C, numeric_features, categorical_features, **merged
    )


def _seed(base: int, *components: int) -> int:
    sequence = np.random.SeedSequence([int(base), *(int(v) for v in components)])
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def make_grouped_splits(
    X: pd.DataFrame,
    y: Any,
    groups: Any,
    *,
    n_splits: int = 10,
    random_state: int = 212,
    allow_fewer_splits: bool = False,
    repeat: int = 1,
    level: str = "CV",
) -> GroupedSplitPlan:
    """Create deterministic grouped folds and audit group isolation/support.

    ``allow_fewer_splits`` is for cluster-bootstrap samples that contain fewer than
    ten unique source studies. It must remain false for canonical 10-fold CV.
    """

    target = _as_binary_target(y)
    group_values = _as_groups(groups, len(target))
    if len(X) != len(target):
        raise ValueError("X and y have different lengths.")
    requested = int(n_splits)
    if requested < 2:
        raise ValueError("At least two grouped folds are required.")
    unique_groups = len(np.unique(group_values))
    if unique_groups < requested:
        if not allow_fewer_splits:
            raise ValueError(
                f"Requested {requested} folds but only {unique_groups} groups exist."
            )
        actual = unique_groups
    else:
        actual = requested
    if actual < 2:
        raise ValueError("At least two unique groups are required.")
    splitter = StratifiedGroupKFold(
        n_splits=actual, shuffle=True, random_state=int(random_state)
    )
    splits = [
        (np.asarray(train, dtype=int), np.asarray(test, dtype=int))
        for train, test in splitter.split(X, target, group_values)
    ]
    audit = audit_grouped_splits(
        splits, target, group_values, repeat=repeat, level=level
    )
    return GroupedSplitPlan(
        splits=splits,
        audit=audit,
        requested_n_splits=requested,
        actual_n_splits=actual,
        random_state=int(random_state),
    )


def make_group_splits(*args: Any, **kwargs: Any) -> GroupedSplitPlan:
    """Compatibility alias for :func:`make_grouped_splits`."""

    return make_grouped_splits(*args, **kwargs)


def audit_grouped_splits(
    splits: Sequence[IndexSplit],
    y: Any,
    groups: Any,
    *,
    repeat: int = 1,
    level: str = "CV",
) -> pd.DataFrame:
    """Verify zero group leakage and exactly-once test-fold coverage."""

    target = _as_binary_target(y)
    group_values = _as_groups(groups, len(target))
    assignment_count = np.zeros(len(target), dtype=int)
    rows: list[dict[str, Any]] = []
    for fold, (train_index, test_index) in enumerate(splits, start=1):
        train_index = np.asarray(train_index, dtype=int)
        test_index = np.asarray(test_index, dtype=int)
        if np.intersect1d(train_index, test_index).size:
            raise AssertionError(f"{level} fold {fold} has row overlap.")
        train_groups = set(group_values[train_index])
        test_groups = set(group_values[test_index])
        overlap = sorted(train_groups.intersection(test_groups))
        if overlap:
            raise AssertionError(f"{level} fold {fold} leaks groups: {overlap[:5]}")
        assignment_count[test_index] += 1
        train_y, test_y = target[train_index], target[test_index]
        rows.append(
            {
                "Level": level,
                "Repeat": int(repeat),
                "Fold": fold,
                "Train_N": len(train_index),
                "Test_N": len(test_index),
                "Train_Positive_N": int(train_y.sum()),
                "Test_Positive_N": int(test_y.sum()),
                "Train_Prevalence": float(train_y.mean()),
                "Test_Prevalence": float(test_y.mean()),
                "Train_Groups": len(train_groups),
                "Test_Groups": len(test_groups),
                "Group_Overlap_N": 0,
                "Train_Single_Class": bool(np.unique(train_y).size < 2),
                "Test_Single_Class": bool(np.unique(test_y).size < 2),
                "Test_Row_Positions": tuple(test_index.tolist()),
                "Test_Group_IDs": tuple(sorted(test_groups)),
            }
        )
    if not np.all(assignment_count == 1):
        counts, frequencies = np.unique(assignment_count, return_counts=True)
        raise AssertionError(
            "Grouped test folds must assign each row exactly once; "
            f"counts={dict(zip(counts.tolist(), frequencies.tolist()))}."
        )
    return pd.DataFrame(rows)


def _objective_name(objective: ProbabilityObjective) -> str:
    if callable(objective):
        return getattr(objective, "__name__", objective.__class__.__name__)
    aliases = {
        "average_precision": "average_precision",
        "pr_auc": "average_precision",
        "roc_auc": "roc_auc",
        "neg_log_loss": "neg_log_loss",
        "neg_brier": "neg_brier",
    }
    key = str(objective).strip().lower()
    if key not in aliases:
        raise ValueError(f"Unsupported probability objective: {objective!r}")
    return aliases[key]


def score_probabilities(
    y_true: Any, probability: Any, objective: ProbabilityObjective
) -> float:
    """Score a complete probability vector; larger is always better."""

    target = _as_binary_target(y_true)
    values = np.asarray(probability, dtype=float).reshape(-1)
    if len(values) != len(target):
        raise ValueError("Probability and target lengths differ.")
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Probabilities must be finite and lie in [0, 1].")
    if callable(objective):
        score = float(objective(target, values))
    else:
        name = _objective_name(objective)
        if name == "average_precision":
            score = float(average_precision_score(target, values))
        elif name == "roc_auc":
            score = float(roc_auc_score(target, values))
        elif name == "neg_log_loss":
            score = -float(log_loss(target, values, labels=[0, 1]))
        elif name == "neg_brier":
            score = -float(brier_score_loss(target, values))
        else:  # guarded above
            raise AssertionError(name)
    if not np.isfinite(score):
        raise RuntimeError("Probability objective returned a non-finite score.")
    return score


def _validated_c_grid(c_grid: Iterable[float]) -> np.ndarray:
    values = np.asarray(list(c_grid), dtype=float)
    if values.ndim != 1 or not len(values):
        raise ValueError("C grid must be a non-empty one-dimensional sequence.")
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Every C must be positive and finite.")
    return np.unique(values)


def pooled_oof_c_search(
    X: pd.DataFrame,
    y: Any,
    groups: Any,
    c_grid: Iterable[float],
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    *,
    objective: ProbabilityObjective = "average_precision",
    n_splits: int = 10,
    random_state: int = 212,
    allow_fewer_splits: bool = False,
    split_plan: GroupedSplitPlan | None = None,
    repeat: int = 1,
    level: str = "C search",
    pipeline_kwargs: Mapping[str, Any] | None = None,
) -> PooledCSearchResult:
    """Tune C using one score from each complete grouped OOF vector."""

    raw = _require_raw_frame(X, numeric_features, categorical_features)
    target = _as_binary_target(y)
    group_values = _as_groups(groups, len(target))
    c_values = _validated_c_grid(c_grid)
    kwargs = dict(pipeline_kwargs or {})
    if split_plan is None:
        split_plan = make_grouped_splits(
            raw,
            target,
            group_values,
            n_splits=n_splits,
            random_state=random_state,
            allow_fewer_splits=allow_fewer_splits,
            repeat=repeat,
            level=level,
        )
    scores, predictions, fit_rows = [], [], []
    oof_by_c: dict[float, np.ndarray] = {}
    for C in c_values:
        oof = np.full(len(raw), np.nan, dtype=float)
        assignments = np.zeros(len(raw), dtype=int)
        for fold, (train_index, test_index) in enumerate(split_plan.splits, start=1):
            estimator = fit_converged_l2(
                _slice_rows(raw, train_index),
                target[train_index],
                float(C),
                numeric_features,
                categorical_features,
                **kwargs,
            )
            probability = estimator.predict_proba(_slice_rows(raw, test_index))[:, 1]
            oof[test_index] = probability
            assignments[test_index] += 1
            fit_rows.append(
                {
                    "Repeat": int(repeat),
                    "Level": level,
                    "Fold": fold,
                    "C": float(C),
                    **logistic_fit_audit(estimator),
                }
            )
        if not np.all(assignments == 1) or not np.isfinite(oof).all():
            raise AssertionError(f"Incomplete OOF vector for C={C:g}.")
        score = score_probabilities(target, oof, objective)
        scores.append(
            {
                "Repeat": int(repeat),
                "C": float(C),
                "Score": score,
                "Objective": _objective_name(objective),
            }
        )
        oof_by_c[float(C)] = oof.copy()
        predictions.extend(
            {
                "Repeat": int(repeat),
                "Row_Position": position,
                "Group": group_values[position],
                "Outcome": int(target[position]),
                "C": float(C),
                "Probability": float(oof[position]),
            }
            for position in range(len(raw))
        )
    score_table = pd.DataFrame(scores).sort_values("C").reset_index(drop=True)
    maximum = float(score_table["Score"].max())
    best_c = float(
        score_table.loc[
            np.isclose(score_table["Score"], maximum, rtol=0, atol=1e-12), "C"
        ].min()
    )
    score_table["Selected_Best"] = score_table["C"].eq(best_c)
    return PooledCSearchResult(
        best_c=best_c,
        best_score=maximum,
        objective_name=_objective_name(objective),
        score_table=score_table,
        oof_probabilities=oof_by_c,
        prediction_table=pd.DataFrame(predictions),
        split_plan=split_plan,
        fit_audit=pd.DataFrame(fit_rows),
    )


def grouped_oof_c_search(*args: Any, **kwargs: Any) -> PooledCSearchResult:
    """Compatibility alias exposing selected_C/selected_oof result properties."""

    return pooled_oof_c_search(*args, **kwargs)


def repeated_grouped_c_search(
    X: pd.DataFrame,
    y: Any,
    groups: Any,
    c_grid: Iterable[float],
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    *,
    objective: ProbabilityObjective = "average_precision",
    n_splits: int = 10,
    n_repeats: int = 10,
    random_state: int = 212,
    allow_fewer_splits: bool = False,
    pipeline_kwargs: Mapping[str, Any] | None = None,
) -> RepeatedCSearchResult:
    """Repeat grouped C search and select the strongest ridge within one SE."""

    if int(n_repeats) < 2:
        raise ValueError("At least two repeats are required for a one-SE rule.")
    searches = [
        pooled_oof_c_search(
            X,
            y,
            groups,
            c_grid,
            numeric_features,
            categorical_features,
            objective=objective,
            n_splits=n_splits,
            random_state=_seed(random_state, 11, repeat),
            allow_fewer_splits=allow_fewer_splits,
            repeat=repeat,
            level="Final repeated C search",
            pipeline_kwargs=pipeline_kwargs,
        )
        for repeat in range(1, int(n_repeats) + 1)
    ]
    repeat_scores = pd.concat([x.score_table for x in searches], ignore_index=True)
    summary = (
        repeat_scores.groupby("C", as_index=False)
        .agg(
            Mean_Score=("Score", "mean"),
            Score_SD=("Score", "std"),
            Repeats=("Score", "size"),
            Best_Count=("Selected_Best", "sum"),
        )
        .sort_values("C")
        .reset_index(drop=True)
    )
    summary["Score_SE"] = summary["Score_SD"] / np.sqrt(summary["Repeats"])
    best_mean = float(summary["Mean_Score"].max())
    best_mean_c = float(
        summary.loc[
            np.isclose(summary["Mean_Score"], best_mean, rtol=0, atol=1e-12),
            "C",
        ].min()
    )
    best_se = float(summary.loc[summary["C"].eq(best_mean_c), "Score_SE"].iloc[0])
    boundary = best_mean - best_se
    summary["One_SE_Eligible"] = summary["Mean_Score"].ge(boundary)
    one_se_c = float(summary.loc[summary["One_SE_Eligible"], "C"].min())
    summary["Selected_Best_Mean"] = summary["C"].eq(best_mean_c)
    summary["Selected_One_SE"] = summary["C"].eq(one_se_c)
    summary["One_SE_Boundary"] = boundary
    return RepeatedCSearchResult(
        best_mean_c=best_mean_c,
        one_se_c=one_se_c,
        objective_name=_objective_name(objective),
        repeat_score_table=repeat_scores,
        summary_table=summary,
        prediction_table=pd.concat([x.prediction_table for x in searches], ignore_index=True),
        fold_audit=pd.concat([x.split_plan.audit for x in searches], ignore_index=True),
        fit_audit=pd.concat([x.fit_audit for x in searches], ignore_index=True),
        searches=searches,
    )


def nested_grouped_cv(
    X: pd.DataFrame,
    y: Any,
    groups: Any,
    c_grid: Iterable[float],
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    *,
    objective: ProbabilityObjective = "average_precision",
    outer_splits: int = 10,
    inner_splits: int = 10,
    n_repeats: int = 1,
    inner_repeats: int = 1,
    inner_selection_rule: str = "best",
    random_state: int = 212,
    pipeline_kwargs: Mapping[str, Any] | None = None,
    store_models: bool = False,
) -> NestedCVResult:
    """Run repeated study-grouped nested CV with pooled inner-OOF tuning.

    ``outer_splits=10`` and ``inner_splits=10`` implement exact 10x10 nested CV.
    ``inner_selection_rule='one_se'`` requires at least two inner repeats; otherwise
    each outer fold selects the maximum pooled inner-OOF score.
    """

    raw = _require_raw_frame(X, numeric_features, categorical_features)
    target = _as_binary_target(y)
    group_values = _as_groups(groups, len(target))
    kwargs = dict(pipeline_kwargs or {})
    rule = str(inner_selection_rule).strip().lower()
    if rule not in {"best", "one_se"}:
        raise ValueError("inner_selection_rule must be 'best' or 'one_se'.")
    if rule == "one_se" and int(inner_repeats) < 2:
        raise ValueError("one-SE inner selection requires inner_repeats >= 2.")

    prediction_rows, selected_rows, fit_rows = [], [], []
    inner_scores, outer_audits, inner_audits = [], [], []
    fitted_models: dict[tuple[int, int], Pipeline] = {}
    for repeat in range(1, int(n_repeats) + 1):
        outer_plan = make_grouped_splits(
            raw,
            target,
            group_values,
            n_splits=outer_splits,
            random_state=_seed(random_state, 101, repeat),
            repeat=repeat,
            level="Outer nested CV",
        )
        outer_audits.append(outer_plan.audit)
        for outer_fold, (train_index, test_index) in enumerate(outer_plan.splits, 1):
            X_train = _slice_rows(raw, train_index)
            y_train = target[train_index]
            groups_train = group_values[train_index]
            inner_seed = _seed(random_state, 202, repeat, outer_fold)
            if rule == "one_se":
                inner = repeated_grouped_c_search(
                    X_train,
                    y_train,
                    groups_train,
                    c_grid,
                    numeric_features,
                    categorical_features,
                    objective=objective,
                    n_splits=inner_splits,
                    n_repeats=inner_repeats,
                    random_state=inner_seed,
                    pipeline_kwargs=kwargs,
                )
                selected_c = inner.one_se_c
                score_frame = inner.repeat_score_table.copy()
                fold_frame = inner.fold_audit.copy()
                inner_fit = inner.fit_audit.copy()
            else:
                inner = pooled_oof_c_search(
                    X_train,
                    y_train,
                    groups_train,
                    c_grid,
                    numeric_features,
                    categorical_features,
                    objective=objective,
                    n_splits=inner_splits,
                    random_state=inner_seed,
                    level="Inner nested CV",
                    pipeline_kwargs=kwargs,
                )
                selected_c = inner.best_c
                score_frame = inner.score_table.copy()
                fold_frame = inner.split_plan.audit.copy()
                inner_fit = inner.fit_audit.copy()
            for frame in (score_frame, fold_frame, inner_fit):
                frame.insert(0, "Outer_Fold", outer_fold)
                frame.insert(0, "Outer_Repeat", repeat)
            inner_scores.append(score_frame)
            inner_audits.append(fold_frame)
            fit_rows.extend(inner_fit.to_dict("records"))

            final_model = fit_converged_l2(
                X_train,
                y_train,
                selected_c,
                numeric_features,
                categorical_features,
                **kwargs,
            )
            probability = final_model.predict_proba(_slice_rows(raw, test_index))[:, 1]
            fit_rows.append(
                {
                    "Outer_Repeat": repeat,
                    "Outer_Fold": outer_fold,
                    "Level": "Outer final refit",
                    "Fold": outer_fold,
                    **logistic_fit_audit(final_model),
                }
            )
            selected_rows.append(
                {
                    "Outer_Repeat": repeat,
                    "Outer_Fold": outer_fold,
                    "Selected_C": float(selected_c),
                    "Selection_Rule": rule,
                    "Train_N": len(train_index),
                    "Test_N": len(test_index),
                    "Train_Groups": len(np.unique(groups_train)),
                    "Test_Groups": len(np.unique(group_values[test_index])),
                }
            )
            prediction_rows.extend(
                {
                    "Outer_Repeat": repeat,
                    "Outer_Fold": outer_fold,
                    "Row_Position": int(position),
                    "Group": group_values[position],
                    "Outcome": int(target[position]),
                    "Probability": float(probability_value),
                    "Selected_C": float(selected_c),
                }
                for position, probability_value in zip(test_index, probability)
            )
            if store_models:
                fitted_models[(repeat, outer_fold)] = final_model

    predictions = pd.DataFrame(prediction_rows).sort_values(
        ["Outer_Repeat", "Row_Position"]
    )
    counts = predictions.groupby("Row_Position").size()
    if len(counts) != len(raw) or not counts.eq(int(n_repeats)).all():
        raise AssertionError("Nested CV did not predict each row once per repeat.")
    aggregate = (
        predictions.groupby(["Row_Position", "Group", "Outcome"], as_index=False)
        .agg(
            Probability=("Probability", "mean"),
            Probability_SD=("Probability", "std"),
            Repeats=("Probability", "size"),
        )
        .sort_values("Row_Position")
        .reset_index(drop=True)
    )
    aggregate["Probability_SD"] = aggregate["Probability_SD"].fillna(0.0)
    repeat_performance = pd.DataFrame(
        [
            {
                "Outer_Repeat": int(repeat),
                **binary_performance(frame["Outcome"], frame["Probability"]),
            }
            for repeat, frame in predictions.groupby("Outer_Repeat")
        ]
    )
    selected_table = pd.DataFrame(selected_rows)
    frequency = (
        selected_table.groupby("Selected_C", as_index=False)
        .size()
        .rename(columns={"size": "Selection_Count"})
        .sort_values("Selected_C")
    )
    frequency["Selection_Fraction"] = frequency["Selection_Count"] / len(selected_table)
    return NestedCVResult(
        objective_name=_objective_name(objective),
        predictions=predictions,
        aggregate_predictions=aggregate,
        repeat_performance=repeat_performance,
        inner_score_table=pd.concat(inner_scores, ignore_index=True),
        selected_c_table=selected_table,
        c_selection_frequency=frequency,
        outer_fold_audit=pd.concat(outer_audits, ignore_index=True),
        inner_fold_audit=pd.concat(inner_audits, ignore_index=True),
        fit_audit=pd.DataFrame(fit_rows),
        fitted_outer_models=fitted_models,
    )


def select_threshold(
    y_true: Any,
    probability: Any,
    *,
    method: str = "f1",
    tie_break: str = "highest",
) -> ThresholdResult:
    """Select a threshold from development-only OOF probabilities."""

    target = _as_binary_target(y_true)
    values = np.asarray(probability, dtype=float).reshape(-1)
    if len(values) != len(target) or not np.isfinite(values).all():
        raise ValueError("Threshold inputs are incomplete or non-finite.")
    if tie_break not in {"highest", "lowest"}:
        raise ValueError("tie_break must be 'highest' or 'lowest'.")
    name = str(method).strip().lower()
    if name == "f1":
        precision, recall, thresholds = precision_recall_curve(target, values)
        if not thresholds.size:
            raise ValueError("Precision-recall curve produced no thresholds.")
        precision, recall = precision[:-1], recall[:-1]
        denominator = precision + recall
        criterion = np.divide(
            2 * precision * recall,
            denominator,
            out=np.zeros_like(denominator),
            where=denominator > 0,
        )
        curve = pd.DataFrame(
            {
                "Threshold": thresholds,
                "Precision": precision,
                "Recall": recall,
                "Criterion": criterion,
            }
        )
    elif name == "youden":
        fpr, tpr, thresholds = roc_curve(target, values)
        finite = np.isfinite(thresholds)
        curve = pd.DataFrame(
            {
                "Threshold": thresholds[finite],
                "FPR": fpr[finite],
                "TPR": tpr[finite],
                "Criterion": (tpr - fpr)[finite],
            }
        )
    else:
        raise ValueError("method must be 'f1' or 'youden'.")
    curve = curve.loc[np.isfinite(curve["Criterion"])].copy()
    optimum = float(curve["Criterion"].max())
    tied = curve.loc[np.isclose(curve["Criterion"], optimum, rtol=0, atol=1e-12)]
    threshold = float(
        tied["Threshold"].max() if tie_break == "highest" else tied["Threshold"].min()
    )
    curve["Selected"] = curve["Threshold"].eq(threshold)
    return ThresholdResult(
        method=name,
        threshold=threshold,
        score=optimum,
        curve_table=curve.reset_index(drop=True),
        tied_optima=len(tied),
    )


def grouped_threshold_bootstrap(
    y_true: Any,
    probability: Any,
    groups: Any,
    *,
    method: str,
    n_replicates: int = 10_000,
    random_state: int = 212,
) -> pd.DataFrame:
    """Quantify OOF operating-threshold instability by resampling studies."""

    target = _as_binary_target(y_true)
    values = np.asarray(probability, dtype=float).reshape(-1)
    group_values = _as_groups(groups, len(target))
    if len(values) != len(target) or not np.isfinite(values).all():
        raise ValueError("Threshold bootstrap inputs are incomplete or non-finite.")
    unique_groups = np.unique(group_values)
    group_indices = {g: np.flatnonzero(group_values == g) for g in unique_groups}
    rng = np.random.default_rng(int(random_state))
    rows = []
    for replicate in range(int(n_replicates)):
        sampled_groups = rng.choice(unique_groups, len(unique_groups), replace=True)
        sampled_index = np.concatenate([group_indices[g] for g in sampled_groups])
        sampled_y = target[sampled_index]
        if np.unique(sampled_y).size < 2:
            rows.append(
                {
                    "Replicate": replicate,
                    "Status": "single_class",
                    "Threshold": np.nan,
                    "Criterion": np.nan,
                    "N": len(sampled_index),
                    "Unique_Groups": len(set(sampled_groups)),
                }
            )
            continue
        result = select_threshold(sampled_y, values[sampled_index], method=method)
        rows.append(
            {
                "Replicate": replicate,
                "Status": "ok",
                "Threshold": result.threshold,
                "Criterion": result.score,
                "N": len(sampled_index),
                "Unique_Groups": len(set(sampled_groups)),
            }
        )
    return pd.DataFrame(rows)


def calibration_intercept_slope(
    y_true: Any,
    probability: Any,
    *,
    clip: float = 1e-8,
    tol: float = 1e-10,
    max_iter: int = 10_000,
) -> tuple[float, float]:
    """Fit calibration intercept/slope with mathematically zero L2 strength.

    ``C=np.inf`` is used via :func:`make_logistic`, avoiding sklearn 1.9's
    deprecated ``penalty`` argument while remaining compatible with older releases.
    """

    target = _as_binary_target(y_true)
    values = np.asarray(probability, dtype=float).reshape(-1)
    if len(values) != len(target):
        raise ValueError("Probability and target lengths differ.")
    clipped = np.clip(values, clip, 1 - clip)
    logit = np.log(clipped / (1 - clipped)).reshape(-1, 1)
    model = make_logistic(
        np.inf,
        solver="lbfgs",
        tol=tol,
        max_iter=max_iter,
        random_state=0,
        class_weight=None,
        effective_penalty="none",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(logit, target)
    if int(np.max(model.n_iter_)) >= int(model.max_iter):
        raise RuntimeError("Calibration regression did not converge.")
    return float(model.intercept_[0]), float(model.coef_[0, 0])


def binary_performance(
    y_true: Any,
    probability: Any,
    threshold: float | None = None,
) -> dict[str, float | int]:
    """Calculate discrimination, proper scores, calibration, and threshold metrics."""

    target = _as_binary_target(y_true)
    values = np.asarray(probability, dtype=float).reshape(-1)
    if len(values) != len(target) or not np.isfinite(values).all():
        raise ValueError("Performance inputs are incomplete or non-finite.")
    intercept, slope = calibration_intercept_slope(target, values)
    result: dict[str, float | int] = {
        "N": len(target),
        "Positive_N": int(target.sum()),
        "Prevalence": float(target.mean()),
        "ROC_AUC": float(roc_auc_score(target, values)),
        "PR_AUC": float(average_precision_score(target, values)),
        "Brier_Score": float(brier_score_loss(target, values)),
        "Log_Loss": float(log_loss(target, values, labels=[0, 1])),
        "Calibration_Intercept": intercept,
        "Calibration_Slope": slope,
    }
    if threshold is not None:
        if not np.isfinite(threshold):
            raise ValueError("Threshold must be finite.")
        predicted = (values >= float(threshold)).astype(int)
        tn, fp, fn, tp = confusion_matrix(target, predicted, labels=[0, 1]).ravel()
        result.update(
            {
                "Threshold": float(threshold),
                "Accuracy": float(accuracy_score(target, predicted)),
                "Recall": float(recall_score(target, predicted, zero_division=0)),
                "Precision": float(
                    precision_score(target, predicted, zero_division=0)
                ),
                "F1": float(f1_score(target, predicted, zero_division=0)),
                "Specificity": float(tn / (tn + fp)) if (tn + fp) else np.nan,
                "Balanced_Accuracy": float(
                    balanced_accuracy_score(target, predicted)
                ),
                "MCC": float(matthews_corrcoef(target, predicted)),
                "TP": int(tp),
                "FP": int(fp),
                "TN": int(tn),
                "FN": int(fn),
            }
        )
    return result


def evaluate_predictions(*args: Any, **kwargs: Any) -> dict[str, float | int]:
    """Compatibility alias for :func:`binary_performance`."""

    return binary_performance(*args, **kwargs)


def design_row_contrasts(
    estimator: Pipeline,
    reference_rows: pd.DataFrame,
    comparison_rows: pd.DataFrame,
    *,
    contrast_ids: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Extract paired raw-design log-odds differences and odds ratios.

    Decision-function differences avoid fragile manual coefficient maps, remain
    correct after standardization, and extend to interaction/spline sensitivity
    models.  In the canonical additive model, rows differing only by a tenfold
    concentration change recover the per-10-fold concentration log-OR exactly.
    """

    if not isinstance(reference_rows, pd.DataFrame) or not isinstance(
        comparison_rows, pd.DataFrame
    ):
        raise TypeError("Paired design rows must be pandas DataFrames.")
    if list(reference_rows.columns) != list(comparison_rows.columns):
        raise ValueError("Reference and comparison columns differ.")
    if len(reference_rows) != len(comparison_rows):
        raise ValueError("Reference and comparison row counts differ.")
    ids = (
        [str(index) for index in range(len(reference_rows))]
        if contrast_ids is None
        else [str(value) for value in contrast_ids]
    )
    if len(ids) != len(reference_rows):
        raise ValueError("contrast_ids has the wrong length.")
    reference_lp = np.asarray(
        estimator.decision_function(reference_rows), dtype=float
    ).reshape(-1)
    comparison_lp = np.asarray(
        estimator.decision_function(comparison_rows), dtype=float
    ).reshape(-1)
    difference = comparison_lp - reference_lp
    return pd.DataFrame(
        {
            "Contrast_ID": ids,
            "Reference_Log_Odds": reference_lp,
            "Comparison_Log_Odds": comparison_lp,
            "Log_Odds_Contrast": difference,
            "Odds_Ratio": np.exp(difference),
        }
    )


def updated_design_rows(
    base_rows: pd.DataFrame, updates: Mapping[str, Any]
) -> pd.DataFrame:
    """Copy raw design rows and apply prespecified scalar/callable interventions."""

    result = base_rows.copy()
    for column, value in updates.items():
        if column not in result.columns:
            raise KeyError(f"Unknown design feature {column!r}.")
        result[column] = value(result[column].copy()) if callable(value) else value
    return result


def feature_names(estimator: Pipeline) -> list[str]:
    names = estimator.named_steps["preprocessor"].get_feature_names_out()
    return [str(value) for value in names]


def solver_crosscheck(
    X: pd.DataFrame,
    y: Any,
    C: float,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    *,
    primary_solver: str = "lbfgs",
    secondary_solver: str = "newton-cholesky",
    primary_tol: float = 1e-8,
    secondary_tol: float = 1e-10,
    max_iter: int = 10_000,
    probability_tolerance: float = 1e-6,
    contrast_tolerance: float = 1e-6,
    contrast_pairs: Sequence[tuple[str, pd.DataFrame, pd.DataFrame]] | None = None,
    pipeline_kwargs: Mapping[str, Any] | None = None,
) -> SolverCrosscheckResult:
    """Fit two solvers and enforce probability and design-contrast agreement."""

    kwargs = dict(pipeline_kwargs or {})
    for key in ("solver", "tol", "max_iter"):
        kwargs.pop(key, None)
    primary = fit_converged_l2(
        X,
        y,
        C,
        numeric_features,
        categorical_features,
        solver=primary_solver,
        tol=primary_tol,
        max_iter=max_iter,
        **kwargs,
    )
    secondary = fit_converged_l2(
        X,
        y,
        C,
        numeric_features,
        categorical_features,
        solver=secondary_solver,
        tol=secondary_tol,
        max_iter=max_iter,
        **kwargs,
    )
    if feature_names(primary) != feature_names(secondary):
        raise AssertionError("Solver cross-check feature orders differ.")
    p1, p2 = primary.predict_proba(X)[:, 1], secondary.predict_proba(X)[:, 1]
    d1, d2 = primary.decision_function(X), secondary.decision_function(X)
    m1, m2 = primary.named_steps["model"], secondary.named_steps["model"]
    probability_delta = float(np.max(np.abs(p1 - p2)))
    decision_delta = float(np.max(np.abs(d1 - d2)))
    coefficient_delta = float(np.max(np.abs(m1.coef_ - m2.coef_)))
    intercept_delta = float(np.max(np.abs(m1.intercept_ - m2.intercept_)))

    contrast_rows = []
    for contrast_id, reference, comparison in contrast_pairs or []:
        primary_values = design_row_contrasts(primary, reference, comparison)
        secondary_values = design_row_contrasts(secondary, reference, comparison)
        primary_value = float(primary_values["Log_Odds_Contrast"].mean())
        secondary_value = float(secondary_values["Log_Odds_Contrast"].mean())
        contrast_rows.append(
            {
                "Contrast_ID": contrast_id,
                "Primary_Log_Odds": primary_value,
                "Secondary_Log_Odds": secondary_value,
                "Absolute_Delta": abs(primary_value - secondary_value),
            }
        )
    contrast_frame = pd.DataFrame(contrast_rows)
    max_contrast_delta = (
        float(contrast_frame["Absolute_Delta"].max())
        if not contrast_frame.empty
        else 0.0
    )
    passed_probability = probability_delta <= float(probability_tolerance)
    passed_contrast = max_contrast_delta <= float(contrast_tolerance)
    summary = pd.DataFrame(
        [
            {
                "Primary_Solver": primary_solver,
                "Secondary_Solver": secondary_solver,
                "Primary_Tolerance": primary_tol,
                "Secondary_Tolerance": secondary_tol,
                "Max_Probability_Delta": probability_delta,
                "Probability_Tolerance": probability_tolerance,
                "Max_Decision_Delta": decision_delta,
                "Max_Coefficient_Delta": coefficient_delta,
                "Intercept_Delta": intercept_delta,
                "Max_Contrast_Delta": max_contrast_delta,
                "Contrast_Tolerance": contrast_tolerance,
                "Passed_Probability": passed_probability,
                "Passed_Contrast": passed_contrast,
                "Passed": bool(passed_probability and passed_contrast),
                "Primary_Iterations": logistic_fit_audit(primary)["Iterations"],
                "Secondary_Iterations": logistic_fit_audit(secondary)["Iterations"],
            }
        ]
    )
    if not bool(summary.iloc[0]["Passed"]):
        raise AssertionError(
            "Solver cross-check failed: "
            f"probability delta={probability_delta:.3e}, "
            f"contrast delta={max_contrast_delta:.3e}."
        )
    return SolverCrosscheckResult(primary, secondary, summary, contrast_frame)


__all__ = [
    "GroupedSplitPlan",
    "NestedCVResult",
    "PooledCSearchResult",
    "PositiveLog10Transformer",
    "RepeatedCSearchResult",
    "SolverCrosscheckResult",
    "ThresholdResult",
    "audit_grouped_splits",
    "binary_performance",
    "build_l2_logistic_pipeline",
    "build_symmetric_preprocessor",
    "calibration_intercept_slope",
    "design_row_contrasts",
    "evaluate_predictions",
    "feature_names",
    "fit_converged_l2",
    "fit_pipeline",
    "grouped_oof_c_search",
    "grouped_threshold_bootstrap",
    "logistic_fit_audit",
    "make_group_splits",
    "make_grouped_splits",
    "make_logistic",
    "nested_grouped_cv",
    "pooled_oof_c_search",
    "repeated_grouped_c_search",
    "score_probabilities",
    "select_threshold",
    "solver_crosscheck",
    "updated_design_rows",
]



