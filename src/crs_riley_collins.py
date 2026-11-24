"""Riley--Collins stability analysis for the CRS logistic classifier.

The module tunes a study-grouped L2 logistic model, repeats model building by
study-cluster bootstrap, and saves restartable batches. External partitions are
not used for tuning.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from io import StringIO
import json
import math
import os
from pathlib import Path
import time
import traceback
from typing import Any, Iterable, Mapping, Sequence
import warnings

import joblib
from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm
from sklearn.calibration import calibration_curve
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut

import crs_logreg_rigorous_core as core


CONTEXT_FEATURES = [
    "Disease_Phenotype",
    "Target",
    "Administration_Route",
    "Drug_Architecture_Class",
    "Drug_Exposure_Pattern",
]

REPORTING_REFERENCES = {
    "Disease_Phenotype": "Solid tumor",
    "Target": "CD20 x CD3",
    "Administration_Route": "IV",
    "Analyte": "IL6",
    "Drug_Architecture_Class": "Full-length IgG-like",
    "Drug_Exposure_Pattern": "Intermittent administration",
}

LEVEL_LABELS = {
    "IFNg": "IFN-γ",
    "IL10": "IL-10",
    "IL6": "IL-6",
    "TNFa": "TNF-α",
}


@dataclass(frozen=True)
class Protocol:
    """Numerical settings with optional environment overrides."""

    seed: int = 212
    n_jobs: int = 6
    c_log10_min: float = -4.0
    c_log10_max: float = 4.0
    c_log10_step: float = 0.5
    expanded_c_log10_min: float = -6.0
    expanded_c_log10_max: float = 6.0
    # Cross-check the selected Newton--Cholesky fit with LBFGS.
    solver: str = "newton-cholesky"
    solver_tol: float = 1e-8
    solver_max_iter: int = 10_000
    crosscheck_solver: str = "lbfgs"
    crosscheck_tol: float = 1e-10
    probability_tolerance: float = 1e-6
    contrast_tolerance: float = 1e-6

    full_min_successful: int = 2_000
    full_max_successful: int = 5_000
    full_batch_size: int = 100
    conditional_min_successful: int = 10_000
    conditional_max_successful: int = 50_000
    conditional_batch_size: int = 1_000
    row_bootstrap_replicates: int = 2_000
    row_batch_size: int = 250
    threshold_replicates: int = 10_000

    stable_transitions: int = 3
    full_endpoint_tolerance_log_or: float = 0.02
    full_mape_tolerance: float = 0.001
    conditional_endpoint_tolerance_log_or: float = 0.01
    maximum_attempt_multiplier: float = 1.20
    minimum_success_fraction: float = 0.90

    figure_dpi: int = 1200
    calibration_curves_to_plot: int = 200
    decision_curve_models_to_plot: int = 200

    @classmethod
    def from_environment(cls) -> "Protocol":
        values: dict[str, Any] = {}
        integer_names = {
            "n_jobs": "CRS_RILEY_N_JOBS",
            "full_min_successful": "CRS_RILEY_FULL_MIN",
            "full_max_successful": "CRS_RILEY_FULL_MAX",
            "full_batch_size": "CRS_RILEY_FULL_BATCH",
            "conditional_min_successful": "CRS_RILEY_CONDITIONAL_MIN",
            "conditional_max_successful": "CRS_RILEY_CONDITIONAL_MAX",
            "conditional_batch_size": "CRS_RILEY_CONDITIONAL_BATCH",
            "row_bootstrap_replicates": "CRS_RILEY_ROW_REPS",
            "row_batch_size": "CRS_RILEY_ROW_BATCH",
            "threshold_replicates": "CRS_RILEY_THRESHOLD_REPS",
            "figure_dpi": "CRS_RILEY_DPI",
        }
        for field_name, env_name in integer_names.items():
            if env_name in os.environ:
                values[field_name] = int(os.environ[env_name])
        if "CRS_RILEY_SEED" in os.environ:
            values["seed"] = int(os.environ["CRS_RILEY_SEED"])
        protocol = cls(**values)
        protocol.validate()
        return protocol

    def validate(self) -> None:
        if self.n_jobs == 0:
            raise ValueError("n_jobs cannot be zero")
        if self.full_min_successful > self.full_max_successful:
            raise ValueError("Full-pipeline minimum exceeds maximum")
        if self.conditional_min_successful > self.conditional_max_successful:
            raise ValueError("Conditional minimum exceeds maximum")
        if self.stable_transitions < 1:
            raise ValueError("stable_transitions must be positive")
        if not 0 < self.minimum_success_fraction <= 1:
            raise ValueError("minimum_success_fraction must lie in (0,1]")

    @property
    def c_grid(self) -> np.ndarray:
        return 10.0 ** np.arange(
            self.c_log10_min,
            self.c_log10_max + self.c_log10_step / 2,
            self.c_log10_step,
        )

    @property
    def expanded_c_grid(self) -> np.ndarray:
        return 10.0 ** np.arange(
            self.expanded_c_log10_min,
            self.expanded_c_log10_max + self.c_log10_step / 2,
            self.c_log10_step,
        )


# Fields that determine each deterministic bootstrap replicate.
_BOOTSTRAP_RESULT_PROTOCOL_FIELDS = frozenset(
    {
        "seed",
        "c_log10_min",
        "c_log10_max",
        "c_log10_step",
        "expanded_c_log10_min",
        "expanded_c_log10_max",
        "solver",
        "solver_tol",
        "solver_max_iter",
    }
)


def _checkpoint_compatibility_protocol(
    current: Protocol,
    saved: Protocol,
) -> Protocol:
    """Build the protocol used to verify checkpoint compatibility."""

    current_values = asdict(current)
    compatible_values = asdict(saved)
    for name in _BOOTSTRAP_RESULT_PROTOCOL_FIELDS:
        compatible_values[name] = current_values[name]
    return Protocol(**compatible_values)


@dataclass
class DataBundle:
    branch: Path
    data_path: Path
    workbook_sha256: str
    input_features: list[str]
    numeric_features: list[str]
    categorical_features: list[str]
    target_feature: str
    target_mapping: dict[str, int]
    frames: dict[str, pd.DataFrame]
    X: dict[str, pd.DataFrame]
    y: dict[str, np.ndarray]
    groups: np.ndarray
    category_universes: dict[str, list[str]]
    dataset_summary: pd.DataFrame


@dataclass
class ContrastDesign:
    table: pd.DataFrame
    reference_rows: pd.DataFrame
    comparison_rows: pd.DataFrame
    context_features: list[str]
    reference_context_key: tuple[str, ...]


@dataclass
class CanonicalResult:
    selected_c: float
    threshold: float
    model: Any
    oof_probability: np.ndarray
    c_scores: pd.DataFrame
    fold_audit: pd.DataFrame
    fit_audit: pd.DataFrame
    point_contrasts: pd.DataFrame
    performance: pd.DataFrame
    partition_probabilities: dict[str, np.ndarray]
    solver_summary: pd.DataFrame
    solver_contrasts: pd.DataFrame
    boundary_expanded: bool


@dataclass
class BootstrapResult:
    kind: str
    audit: pd.DataFrame
    contrasts: np.ndarray
    contrast_valid: np.ndarray
    predictions: dict[str, np.ndarray]
    convergence: pd.DataFrame
    complete: bool
    successful: int
    batch_files: list[Path]


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _atomic_json(payload: Mapping[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_jsonable(payload), indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _partition_rows(source: pd.DataFrame, record_ids: Sequence[Any], label: str) -> pd.DataFrame:
    ids = source["Record_ID"].astype("string")
    if ids.duplicated().any():
        raise ValueError("Record_ID must be unique")
    indexed = source.assign(_record_id=ids).set_index("_record_id")
    requested = [str(item) for item in record_ids]
    missing = [item for item in requested if item not in indexed.index]
    if missing:
        raise KeyError(f"{label} record IDs missing: {missing[:5]}")
    result = indexed.loc[requested].reset_index(drop=True).copy()
    if result["Record_ID"].astype(str).tolist() != requested:
        raise AssertionError(f"{label} order was not reconstructed exactly")
    return result


def load_data(
    branch: str | Path,
    *,
    data_path: str | Path | None = None,
    model_dir: str | Path | None = None,
) -> DataBundle:
    """Load saved partitions and study/drug metadata."""

    branch = Path(branch).expanduser().resolve()
    data_path = (
        branch / "data" / "CRS_harmonized.xlsx"
        if data_path is None
        else Path(data_path).expanduser().resolve()
    )
    model_dir = (
        branch / "results" / "models" / "Logistic Regression"
        if model_dir is None
        else Path(model_dir).expanduser().resolve()
    )
    schema = joblib.load(model_dir / "Logistic Regression_feature_schema.joblib")
    if not data_path.exists():
        raise FileNotFoundError(data_path)
    workbook_hash = _sha256_file(data_path)
    expected = schema.get("model_ready_workbook_sha256")
    if expected and expected != workbook_hash:
        raise AssertionError("Model-ready workbook hash differs from saved schema")

    import sys

    sys.path.insert(0, str(branch / "src"))
    from crs_feature_engineering import add_derived_model_features

    source = pd.read_excel(data_path, sheet_name="Include_and_FLAGS")
    source = add_derived_model_features(source, dataset_name="Riley-Collins stability")
    training = _partition_rows(source, schema["development_fit_record_ids"], "training")
    internal = _partition_rows(source, schema["internal_holdout_record_ids"], "internal")
    external_mask = (
        source["Include/Exclude"].astype("string").str.strip().str.upper().eq("EXTERNAL")
    )
    external = source.loc[external_mask].reset_index(drop=True).copy()
    frames = {"Training": training, "Internal": internal, "External": external}

    input_features = list(schema["input_features"])
    numeric_features = list(schema["numeric_features"])
    categorical_features = list(schema["categorical_features"])
    target_feature = str(schema["target_feature"])
    target_mapping = {str(k): int(v) for k, v in schema["target_class_mapping"].items()}
    X: dict[str, pd.DataFrame] = {}
    y: dict[str, np.ndarray] = {}
    for label, frame in frames.items():
        design = frame.loc[:, input_features].copy()
        for name in numeric_features:
            design[name] = pd.to_numeric(design[name], errors="raise").astype(float)
            if (design[name] <= 0).any() or not np.isfinite(design[name]).all():
                raise ValueError(f"{label} {name} must be positive and finite")
        for name in categorical_features:
            design[name] = design[name].astype("string").str.strip().astype(str)
        if design.isna().any().any():
            raise ValueError(f"{label} contains missing model inputs")
        target = frame[target_feature].astype("string").str.strip().map(target_mapping)
        if target.isna().any():
            raise ValueError(f"{label} contains unrecognized target labels")
        values = target.astype(int).to_numpy()
        if np.unique(values).size != 2:
            raise ValueError(f"{label} must contain both classes")
        X[label] = design
        y[label] = values

    groups = training["Study_ID"].astype("string").str.strip().astype(str).to_numpy()
    category_universes = {
        name: sorted(X["Training"][name].astype(str).unique().tolist())
        for name in categorical_features
    }
    summary = pd.DataFrame(
        [
            {
                "Partition": label,
                "N": len(frame),
                "Grade_2plus_N": int(y[label].sum()),
                "Grade_0to1_N": int(len(frame) - y[label].sum()),
                "Prevalence": float(y[label].mean()),
                "Studies": int(frame["Study_ID"].nunique()),
                "Drugs": int(frame["Dose_Drug"].nunique()),
            }
            for label, frame in frames.items()
        ]
    )
    return DataBundle(
        branch=branch,
        data_path=data_path,
        workbook_sha256=workbook_hash,
        input_features=input_features,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        target_feature=target_feature,
        target_mapping=target_mapping,
        frames=frames,
        X=X,
        y=y,
        groups=groups,
        category_universes=category_universes,
        dataset_summary=summary,
    )


def build_contrasts(data: DataBundle) -> ContrastDesign:
    """Define reporting contrasts from the development partition."""

    training = data.frames["Training"]
    X = data.X["Training"]
    base: dict[str, Any] = {}
    for name in data.numeric_features:
        base[name] = float(10 ** np.median(np.log10(X[name].astype(float))))
    for name in data.categorical_features:
        requested = REPORTING_REFERENCES.get(name)
        levels = data.category_universes[name]
        base[name] = requested if requested in levels else str(X[name].mode().iloc[0])

    rows: list[dict[str, Any]] = []
    references: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []

    reference = dict(base)
    comparison = dict(base)
    comparison[data.numeric_features[0]] = float(reference[data.numeric_features[0]] * 10.0)
    rows.append(
        {
            "Term_ID": "concentration_10fold",
            "Term_Group": "Concentration",
            "Term_Label": "10-fold concentration increase",
            "Reference_Label": "No concentration change",
        }
    )
    references.append(reference)
    comparisons.append(comparison)

    analyte_ref = str(base["Analyte"])
    for level in data.category_universes["Analyte"]:
        if level == analyte_ref:
            continue
        reference = dict(base)
        comparison = dict(base)
        comparison["Analyte"] = level
        rows.append(
            {
                "Term_ID": f"analyte_{level}_vs_{analyte_ref}",
                "Term_Group": "Analyte",
                "Term_Label": f"{LEVEL_LABELS.get(level, level)} vs {LEVEL_LABELS.get(analyte_ref, analyte_ref)}",
                "Reference_Label": LEVEL_LABELS.get(analyte_ref, analyte_ref),
            }
        )
        references.append(reference)
        comparisons.append(comparison)

    context_support = (
        training.groupby(CONTEXT_FEATURES, dropna=False, observed=False)
        .agg(
            N=("Record_ID", "size"),
            Grade_2plus_N=(
                data.target_feature,
                lambda values: values.astype(str).str.strip().eq("HIGH (2+)").sum(),
            ),
            Study_N=("Study_ID", "nunique"),
            Drug_N=("Dose_Drug", "nunique"),
        )
        .reset_index()
        .sort_values(["N", "Target"], ascending=[False, True])
        .reset_index(drop=True)
    )
    context_support["Context_ID"] = [
        f"CTX{index:02d}" for index in range(1, len(context_support) + 1)
    ]
    context_support["Context_Key"] = context_support[CONTEXT_FEATURES].astype(str).agg(tuple, axis=1)
    context_support["Context_Label"] = context_support.apply(
        lambda row: " | ".join(str(row[name]) for name in CONTEXT_FEATURES), axis=1
    )
    reference_context_key = tuple(context_support.iloc[0]["Context_Key"])
    reference_context_label = str(context_support.iloc[0]["Context_Label"])
    for _, context in context_support.iloc[1:].iterrows():
        reference = dict(base)
        comparison = dict(base)
        for name, value in zip(CONTEXT_FEATURES, reference_context_key):
            reference[name] = value
        context_key = tuple(str(context[name]) for name in CONTEXT_FEATURES)
        for name, value in zip(CONTEXT_FEATURES, context_key):
            comparison[name] = value
        rows.append(
            {
                "Term_ID": f"context_{context['Context_ID']}_vs_{context_support.iloc[0]['Context_ID']}",
                "Term_Group": "Observed joint context",
                "Term_Label": str(context["Context_Label"]),
                "Reference_Label": reference_context_label,
                "Context_N": int(context["N"]),
                "Context_Study_N": int(context["Study_N"]),
                "Context_Drug_N": int(context["Drug_N"]),
            }
        )
        references.append(reference)
        comparisons.append(comparison)

    table = pd.DataFrame(rows)
    reference_rows = pd.DataFrame(references).loc[:, data.input_features]
    comparison_rows = pd.DataFrame(comparisons).loc[:, data.input_features]
    for frame in (reference_rows, comparison_rows):
        for name in data.numeric_features:
            frame[name] = frame[name].astype(float)
        for name in data.categorical_features:
            frame[name] = frame[name].astype(str)
    return ContrastDesign(
        table=table,
        reference_rows=reference_rows,
        comparison_rows=comparison_rows,
        context_features=list(CONTEXT_FEATURES),
        reference_context_key=reference_context_key,
    )


def _contrast_presence(frame: pd.DataFrame, design: ContrastDesign) -> np.ndarray:
    valid = np.ones(len(design.table), dtype=bool)
    analytes = set(frame["Analyte"].astype(str))
    reference_analyte = REPORTING_REFERENCES["Analyte"]
    context_keys = set(frame[CONTEXT_FEATURES].astype(str).agg(tuple, axis=1))
    for index, row in design.table.iterrows():
        group = row["Term_Group"]
        if group == "Analyte":
            level = str(design.comparison_rows.iloc[index]["Analyte"])
            valid[index] = level in analytes and reference_analyte in analytes
        elif group == "Observed joint context":
            comparison_key = tuple(
                str(design.comparison_rows.iloc[index][name]) for name in CONTEXT_FEATURES
            )
            valid[index] = (
                comparison_key in context_keys and design.reference_context_key in context_keys
            )
    return valid


def extract_contrasts(model: Any, design: ContrastDesign) -> np.ndarray:
    frame = core.design_row_contrasts(
        model,
        design.reference_rows,
        design.comparison_rows,
        contrast_ids=design.table["Term_ID"].astype(str).tolist(),
    )
    return frame["Log_Odds_Contrast"].to_numpy(dtype=float).copy()


def make_loso_plan(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, level: str) -> core.GroupedSplitPlan:
    """Make deterministic internal-external folds, one literature study at a time."""

    splitter = LeaveOneGroupOut()
    splits = [
        (np.asarray(train, dtype=int), np.asarray(test, dtype=int))
        for train, test in splitter.split(X, y, groups)
    ]
    if len(splits) < 2:
        raise ValueError("LOSO tuning requires at least two unique studies")
    audit = core.audit_grouped_splits(splits, y, groups, repeat=1, level=level)
    return core.GroupedSplitPlan(
        splits=splits,
        audit=audit,
        requested_n_splits=len(splits),
        actual_n_splits=len(splits),
        random_state=0,
    )


def _pipeline_kwargs(data: DataBundle, protocol: Protocol, *, solver: str | None = None, tol: float | None = None) -> dict[str, Any]:
    return {
        "categorical_categories": data.category_universes,
        "standardize_log10": True,
        "solver": protocol.solver if solver is None else solver,
        "tol": protocol.solver_tol if tol is None else tol,
        "max_iter": protocol.solver_max_iter,
        "random_state": protocol.seed,
        "class_weight": None,
    }


def tune_c_loso(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    data: DataBundle,
    protocol: Protocol,
    objective: str,
    *,
    c_scale: float = 1.0,
    level: str = "LOSO C tuning",
) -> tuple[float, float, np.ndarray, pd.DataFrame, pd.DataFrame, pd.DataFrame, bool]:
    """Tune nominal C from a complete pooled LOSO probability vector."""

    plan = make_loso_plan(X, y, groups, level)

    def run(grid: np.ndarray) -> core.PooledCSearchResult:
        return core.pooled_oof_c_search(
            X,
            y,
            groups,
            np.asarray(grid, dtype=float) * float(c_scale),
            data.numeric_features,
            data.categorical_features,
            objective=objective,
            split_plan=plan,
            repeat=1,
            level=level,
            pipeline_kwargs=_pipeline_kwargs(data, protocol),
        )

    result = run(protocol.c_grid)
    nominal = result.best_c / float(c_scale)
    boundary = bool(
        np.isclose(nominal, protocol.c_grid[0], rtol=0, atol=1e-15)
        or np.isclose(nominal, protocol.c_grid[-1], rtol=0, atol=1e-12)
    )
    if boundary:
        result = run(protocol.expanded_c_grid)
        nominal = result.best_c / float(c_scale)
    score_table = result.score_table.copy()
    score_table["Effective_C"] = score_table["C"]
    score_table["Nominal_C"] = score_table["C"] / float(c_scale)
    score_table["Boundary_Expanded"] = boundary
    oof = result.oof_probabilities[result.best_c].copy()
    return (
        float(nominal),
        float(result.best_c),
        oof,
        score_table,
        result.split_plan.audit.copy(),
        result.fit_audit.copy(),
        boundary,
    )


def _safe_performance(y: np.ndarray, probability: np.ndarray, threshold: float) -> dict[str, Any]:
    try:
        return dict(core.binary_performance(y, probability, threshold))
    except Exception as error:
        return {
            "N": len(y),
            "Positive_N": int(np.sum(y)),
            "Prevalence": float(np.mean(y)),
            "ROC_AUC": float(roc_auc_score(y, probability)) if np.unique(y).size == 2 else np.nan,
            "PR_AUC": float(average_precision_score(y, probability)) if np.unique(y).size == 2 else np.nan,
            "Brier_Score": float(brier_score_loss(y, probability)),
            "Log_Loss": float(log_loss(y, probability, labels=[0, 1])),
            "Calibration_Intercept": np.nan,
            "Calibration_Slope": np.nan,
            "Calibration_Error": f"{type(error).__name__}: {error}",
        }


def fit_canonical(
    data: DataBundle,
    design: ContrastDesign,
    protocol: Protocol,
    objective: str,
    threshold_method: str,
) -> CanonicalResult:
    X = data.X["Training"]
    y = data.y["Training"]
    (
        nominal_c,
        effective_c,
        oof,
        c_scores,
        fold_audit,
        fit_audit,
        boundary,
    ) = tune_c_loso(X, y, data.groups, data, protocol, objective)
    threshold_result = core.select_threshold(y, oof, method=threshold_method)
    model = core.fit_converged_l2(
        X,
        y,
        effective_c,
        data.numeric_features,
        data.categorical_features,
        **_pipeline_kwargs(data, protocol),
    )
    point_values = extract_contrasts(model, design)
    point = design.table.copy()
    point["Log_Odds_Contrast"] = point_values
    point["Odds_Ratio"] = np.exp(point_values)
    point["Valid_In_Development"] = _contrast_presence(data.frames["Training"], design)

    crosscheck_pairs = [
        (
            str(design.table.iloc[index]["Term_ID"]),
            design.reference_rows.iloc[[index]].copy(),
            design.comparison_rows.iloc[[index]].copy(),
        )
        for index in range(len(design.table))
    ]
    crosscheck = core.solver_crosscheck(
        X,
        y,
        effective_c,
        data.numeric_features,
        data.categorical_features,
        primary_solver=protocol.solver,
        secondary_solver=protocol.crosscheck_solver,
        primary_tol=protocol.solver_tol,
        secondary_tol=protocol.crosscheck_tol,
        max_iter=protocol.solver_max_iter,
        probability_tolerance=protocol.probability_tolerance,
        contrast_tolerance=protocol.contrast_tolerance,
        contrast_pairs=crosscheck_pairs,
        pipeline_kwargs={
            "categorical_categories": data.category_universes,
            "standardize_log10": True,
            "random_state": protocol.seed,
            "class_weight": None,
        },
    )

    partition_probabilities: dict[str, np.ndarray] = {"Training_LOSO": oof.copy()}
    performance_rows = []
    for label in ("Training", "Internal", "External"):
        probability = oof if label == "Training" else model.predict_proba(data.X[label])[:, 1]
        partition_probabilities[label] = probability.copy()
        performance_rows.append(
            {
                "Partition": "Training LOSO" if label == "Training" else label,
                **_safe_performance(data.y[label], probability, threshold_result.threshold),
            }
        )
    return CanonicalResult(
        selected_c=nominal_c,
        threshold=float(threshold_result.threshold),
        model=model,
        oof_probability=oof,
        c_scores=c_scores,
        fold_audit=fold_audit,
        fit_audit=fit_audit,
        point_contrasts=point,
        performance=pd.DataFrame(performance_rows),
        partition_probabilities=partition_probabilities,
        solver_summary=crosscheck.summary,
        solver_contrasts=crosscheck.contrast_comparison,
        boundary_expanded=boundary,
    )


def _seed(base_seed: int, stream: int, replicate: int) -> int:
    sequence = np.random.SeedSequence([int(base_seed), int(stream), int(replicate)])
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def _sample_indices(kind: str, replicate: int, data: DataBundle, protocol: Protocol) -> tuple[np.ndarray, int, str]:
    rng = np.random.default_rng(_seed(protocol.seed, {"full": 101, "conditional": 202, "row": 303}[kind], replicate))
    n = len(data.X["Training"])
    if kind == "row":
        index = rng.choice(np.arange(n), size=n, replace=True).astype(int)
        return index, int(np.unique(data.groups[index]).size), json.dumps({})
    unique_groups = np.asarray(pd.unique(data.groups), dtype=object)
    group_indices = {group: np.flatnonzero(data.groups == group) for group in unique_groups}
    sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
    index = np.concatenate([group_indices[group] for group in sampled]).astype(int)
    values, counts = np.unique(sampled, return_counts=True)
    multiplicities = {str(group): int(count) for group, count in zip(values, counts)}
    return index, len(values), json.dumps(multiplicities, sort_keys=True)


def _bootstrap_worker(
    kind: str,
    replicate: int,
    data: DataBundle,
    design: ContrastDesign,
    protocol: Protocol,
    objective: str,
    threshold_method: str,
    canonical_c: float,
    canonical_threshold: float,
) -> dict[str, Any]:
    started = time.perf_counter()
    result: dict[str, Any] = {
        "Replicate": int(replicate),
        "Kind": kind,
        "Status": "failed",
        "Error": "",
    }
    prediction_template = {
        label: np.full(len(data.X[label]), np.nan, dtype=np.float32)
        for label in ("Training", "Internal", "External")
    }
    result["Predictions"] = prediction_template
    result["Contrasts"] = np.full(len(design.table), np.nan, dtype=np.float32)
    result["Contrast_Valid"] = np.zeros(len(design.table), dtype=bool)
    try:
        index, unique_studies, multiplicities = _sample_indices(kind, replicate, data, protocol)
        X_sample = data.X["Training"].iloc[index].reset_index(drop=True)
        y_sample = data.y["Training"][index]
        groups_sample = data.groups[index]
        if np.unique(y_sample).size != 2:
            raise ValueError("single-class bootstrap sample")
        sample_n = len(index)
        c_scale = len(data.X["Training"]) / float(sample_n)
        boundary = False
        c_scores_rows = 0
        if kind == "full":
            (
                selected_nominal_c,
                selected_effective_c,
                oof,
                score_table,
                _,
                tuning_audit,
                boundary,
            ) = tune_c_loso(
                X_sample,
                y_sample,
                groups_sample,
                data,
                protocol,
                objective,
                c_scale=c_scale,
                level="Bootstrap LOSO C tuning",
            )
            threshold = core.select_threshold(y_sample, oof, method=threshold_method).threshold
            c_scores_rows = len(score_table)
            tuning_iterations = int(tuning_audit["Iterations"].max())
        else:
            selected_nominal_c = float(canonical_c)
            selected_effective_c = float(canonical_c * c_scale)
            threshold = float(canonical_threshold)
            tuning_iterations = np.nan
        model = core.fit_converged_l2(
            X_sample,
            y_sample,
            selected_effective_c,
            data.numeric_features,
            data.categorical_features,
            **_pipeline_kwargs(data, protocol),
        )
        audit = core.logistic_fit_audit(model)
        contrast_values = extract_contrasts(model, design)
        valid = _contrast_presence(data.frames["Training"].iloc[index], design)
        contrast_values = np.where(valid, contrast_values, np.nan)
        result["Contrasts"] = contrast_values.astype(np.float32)
        result["Contrast_Valid"] = valid
        if kind == "full":
            for label in prediction_template:
                result["Predictions"][label] = model.predict_proba(data.X[label])[:, 1].astype(np.float32)
        result.update(
            {
                "Status": "ok",
                "N": int(sample_n),
                "Positive_N": int(y_sample.sum()),
                "Unique_Studies": int(unique_studies),
                "Study_Multiplicities": multiplicities,
                "Nominal_C": float(selected_nominal_c),
                "Effective_C": float(selected_effective_c),
                "C_Scale": float(c_scale),
                "Threshold": float(threshold),
                "C_Grid_Rows": int(c_scores_rows),
                "Boundary_Expanded": bool(boundary),
                "Tuning_Max_Iterations": tuning_iterations,
                "Final_Iterations": int(audit["Iterations"]),
                "Elapsed_Seconds": float(time.perf_counter() - started),
            }
        )
    except Exception as error:
        result.update(
            {
                "Status": "failed",
                "Error": f"{type(error).__name__}: {error}",
                "Traceback": traceback.format_exc(limit=8),
                "Elapsed_Seconds": float(time.perf_counter() - started),
            }
        )
    return result


def _fingerprint(
    kind: str,
    data: DataBundle,
    design: ContrastDesign,
    protocol: Protocol,
    objective: str,
    threshold_method: str,
    canonical_c: float,
    canonical_threshold: float,
) -> str:
    payload = {
        "kind": kind,
        "workbook_sha256": data.workbook_sha256,
        "input_features": data.input_features,
        "category_universes": data.category_universes,
        "contrast_table": design.table.fillna("").to_dict("records"),
        "reference_rows": design.reference_rows.to_dict("records"),
        "comparison_rows": design.comparison_rows.to_dict("records"),
        "protocol": asdict(protocol),
        "objective": objective,
        "threshold_method": threshold_method,
        "canonical_c": canonical_c,
        "canonical_threshold": canonical_threshold,
    }
    encoded = json.dumps(_jsonable(payload), sort_keys=True, separators=(",", ":")).encode()
    return sha256(encoded).hexdigest()


def _save_batch(path: Path, results: list[dict[str, Any]], partitions: Sequence[str]) -> None:
    audit_rows = []
    for item in results:
        audit_rows.append({key: value for key, value in item.items() if key not in {"Predictions", "Contrasts", "Contrast_Valid", "Traceback"}})
    audit = pd.DataFrame(audit_rows)
    arrays: dict[str, np.ndarray] = {
        "replicate": audit["Replicate"].to_numpy(dtype=int),
        "contrasts": np.vstack([item["Contrasts"] for item in results]).astype(np.float32),
        "contrast_valid": np.vstack([item["Contrast_Valid"] for item in results]).astype(bool),
        "audit_json": np.asarray(audit.to_json(orient="records")),
    }
    for label in partitions:
        arrays[f"prediction_{label.lower()}"] = np.vstack(
            [item["Predictions"][label] for item in results]
        ).astype(np.float32)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)


def _load_batches(paths: Sequence[Path], partitions: Sequence[str], kind: str) -> BootstrapResult:
    audits, contrasts, valid = [], [], []
    predictions = {label: [] for label in partitions}
    for path in sorted(paths):
        with np.load(path, allow_pickle=False) as archive:
            audits.append(
                pd.read_json(
                    StringIO(str(archive["audit_json"].item())), orient="records"
                )
            )
            contrasts.append(np.asarray(archive["contrasts"], dtype=np.float32))
            valid.append(np.asarray(archive["contrast_valid"], dtype=bool))
            for label in partitions:
                predictions[label].append(np.asarray(archive[f"prediction_{label.lower()}"], dtype=np.float32))
    audit = pd.concat(audits, ignore_index=True) if audits else pd.DataFrame()
    if {"Boundary_Expanded", "Nominal_C"}.issubset(audit.columns):
        nominal_c = pd.to_numeric(audit["Nominal_C"], errors="coerce").to_numpy(float)
        expanded = audit["Boundary_Expanded"].fillna(False).astype(bool).to_numpy()
        audit["Expanded_Grid_Endpoint_Hit"] = expanded & (
            np.isclose(nominal_c, 1e-6, rtol=0, atol=1e-15)
            | np.isclose(nominal_c, 1e6, rtol=0, atol=1e-6)
        )
    contrast_matrix = np.vstack(contrasts) if contrasts else np.empty((0, 0), dtype=np.float32)
    valid_matrix = np.vstack(valid) if valid else np.empty((0, 0), dtype=bool)
    prediction_matrices = {
        label: np.vstack(values) if values else np.empty((0, 0), dtype=np.float32)
        for label, values in predictions.items()
    }
    successful = int(audit["Status"].eq("ok").sum()) if not audit.empty else 0
    return BootstrapResult(
        kind=kind,
        audit=audit,
        contrasts=contrast_matrix,
        contrast_valid=valid_matrix,
        predictions=prediction_matrices,
        convergence=pd.DataFrame(),
        complete=False,
        successful=successful,
        batch_files=list(paths),
    )


def _successful_view(result: BootstrapResult) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    if result.audit.empty or "Status" not in result.audit:
        return (
            result.audit.copy(),
            result.contrasts.copy(),
            result.contrast_valid.copy(),
            {label: matrix.copy() for label, matrix in result.predictions.items()},
        )
    mask = result.audit["Status"].eq("ok").to_numpy()
    return (
        result.audit.loc[mask].reset_index(drop=True),
        result.contrasts[mask],
        result.contrast_valid[mask],
        {label: matrix[mask] for label, matrix in result.predictions.items()},
    )


def _full_convergence(
    result: BootstrapResult,
    canonical_training_probability: np.ndarray,
    protocol: Protocol,
    batch_size: int,
) -> tuple[pd.DataFrame, bool]:
    audit, contrasts, _, predictions = _successful_view(result)
    rows = []
    if len(audit) < batch_size:
        return pd.DataFrame(), False
    counts = list(range(batch_size, len(audit) + 1, batch_size))
    if counts[-1] != len(audit):
        counts.append(len(audit))
    for count in counts:
        primary = contrasts[:count, 0]
        primary = primary[np.isfinite(primary)]
        if not len(primary):
            continue
        train = predictions["Training"][:count]
        mape = float(np.mean(np.abs(train - canonical_training_probability[None, :])))
        rows.append(
            {
                "Successful_N": count,
                "Primary_Lower": float(np.quantile(primary, 0.025)),
                "Primary_Upper": float(np.quantile(primary, 0.975)),
                "Mean_MAPE": mape,
            }
        )
    frame = pd.DataFrame(rows)
    if len(frame) <= protocol.stable_transitions:
        return frame, False
    differences = frame[["Primary_Lower", "Primary_Upper", "Mean_MAPE"]].diff().abs()
    recent = differences.tail(protocol.stable_transitions)
    stable = bool(
        (recent[["Primary_Lower", "Primary_Upper"]] <= protocol.full_endpoint_tolerance_log_or).all().all()
        and (recent["Mean_MAPE"] <= protocol.full_mape_tolerance).all()
    )
    frame["Stable_At_End"] = False
    frame.loc[frame.index[-1], "Stable_At_End"] = stable
    return frame, stable


def _conditional_convergence(result: BootstrapResult, protocol: Protocol, batch_size: int) -> tuple[pd.DataFrame, bool]:
    audit, contrasts, _, _ = _successful_view(result)
    rows = []
    counts = list(range(batch_size, len(audit) + 1, batch_size))
    if counts and counts[-1] != len(audit):
        counts.append(len(audit))
    for count in counts:
        primary = contrasts[:count, 0]
        primary = primary[np.isfinite(primary)]
        if len(primary):
            rows.append(
                {
                    "Successful_N": count,
                    "Primary_Lower": float(np.quantile(primary, 0.025)),
                    "Primary_Upper": float(np.quantile(primary, 0.975)),
                }
            )
    frame = pd.DataFrame(rows)
    if len(frame) <= protocol.stable_transitions:
        return frame, False
    recent = frame[["Primary_Lower", "Primary_Upper"]].diff().abs().tail(protocol.stable_transitions)
    stable = bool((recent <= protocol.conditional_endpoint_tolerance_log_or).all().all())
    frame["Stable_At_End"] = False
    frame.loc[frame.index[-1], "Stable_At_End"] = stable
    return frame, stable


def run_bootstrap(
    kind: str,
    data: DataBundle,
    design: ContrastDesign,
    protocol: Protocol,
    objective: str,
    threshold_method: str,
    canonical: CanonicalResult,
    checkpoint_dir: str | Path,
) -> BootstrapResult:
    """Run/resume a deterministic bootstrap and empirically audit endpoint stability."""

    if kind not in {"full", "conditional", "row"}:
        raise ValueError(kind)
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    partitions = ("Training", "Internal", "External") if kind == "full" else ()
    fingerprint = _fingerprint(
        kind,
        data,
        design,
        protocol,
        objective,
        threshold_method,
        canonical.selected_c,
        canonical.threshold,
    )
    metadata_path = checkpoint_dir / f"{kind}_metadata.json"
    if metadata_path.exists():
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        if existing.get("fingerprint") != fingerprint:
            saved_payload = existing.get("protocol")
            if not isinstance(saved_payload, Mapping):
                raise RuntimeError(
                    f"Checkpoint fingerprint mismatch for {kind}; "
                    "saved protocol is unavailable."
                )

            try:
                saved_protocol = Protocol(**saved_payload)
            except Exception as error:
                raise RuntimeError(
                    f"Checkpoint fingerprint mismatch for {kind}; "
                    "saved protocol could not be reconstructed."
                ) from error

            compatibility_protocol = _checkpoint_compatibility_protocol(
                protocol,
                saved_protocol,
            )
            compatible_fingerprint = _fingerprint(
                kind,
                data,
                design,
                compatibility_protocol,
                objective,
                threshold_method,
                canonical.selected_c,
                canonical.threshold,
            )
            if existing.get("fingerprint") != compatible_fingerprint:
                raise RuntimeError(
                    f"Checkpoint fingerprint mismatch for {kind}; "
                    "a result-affecting setting changed."
                )

            existing["requested_protocol"] = asdict(protocol)
            existing["resume_note"] = (
                "Existing deterministic replicates reused after changing only "
                "computational or stopping-rule settings."
            )
            _atomic_json(existing, metadata_path)
    else:
        _atomic_json(
            {
                "fingerprint": fingerprint,
                "kind": kind,
                "protocol": asdict(protocol),
                "objective": objective,
                "threshold_method": threshold_method,
                "workbook_sha256": data.workbook_sha256,
            },
            metadata_path,
        )

    if kind == "full":
        minimum, maximum, batch_size = (
            protocol.full_min_successful,
            protocol.full_max_successful,
            protocol.full_batch_size,
        )
    elif kind == "conditional":
        minimum, maximum, batch_size = (
            protocol.conditional_min_successful,
            protocol.conditional_max_successful,
            protocol.conditional_batch_size,
        )
    else:
        minimum = maximum = protocol.row_bootstrap_replicates
        batch_size = protocol.row_batch_size
    maximum_attempts = int(math.ceil(maximum * protocol.maximum_attempt_multiplier))

    batch_paths = sorted(checkpoint_dir.glob(f"{kind}_batch_*.npz"))
    loaded = _load_batches(batch_paths, partitions, kind)
    next_attempt = int(loaded.audit["Replicate"].max() + 1) if not loaded.audit.empty else 0
    started = time.perf_counter()
    while True:
        loaded = _load_batches(sorted(checkpoint_dir.glob(f"{kind}_batch_*.npz")), partitions, kind)
        if kind == "full":
            convergence, stable = _full_convergence(
                loaded,
                canonical.partition_probabilities["Training"],
                protocol,
                batch_size,
            )
        elif kind == "conditional":
            convergence, stable = _conditional_convergence(loaded, protocol, batch_size)
        else:
            convergence, stable = pd.DataFrame(), loaded.successful >= minimum
        loaded.convergence = convergence
        if loaded.successful >= minimum and (stable or kind == "row"):
            loaded.complete = True
            break
        if loaded.successful >= maximum:
            loaded.complete = False
            break
        if next_attempt >= maximum_attempts:
            raise RuntimeError(
                f"{kind} exhausted {maximum_attempts} attempts with {loaded.successful} successes"
            )
        end = min(next_attempt + batch_size, maximum_attempts)
        tasks = range(next_attempt, end)
        print(
            f"{kind}: attempts {next_attempt + 1}-{end}; "
            f"successful so far={loaded.successful}; elapsed={time.perf_counter()-started:.1f}s",
            flush=True,
        )
        with parallel_config(backend="loky", inner_max_num_threads=1):
            results = Parallel(n_jobs=protocol.n_jobs, verbose=0)(
                delayed(_bootstrap_worker)(
                    kind,
                    replicate,
                    data,
                    design,
                    protocol,
                    objective,
                    threshold_method,
                    canonical.selected_c,
                    canonical.threshold,
                )
                for replicate in tasks
            )
        path = checkpoint_dir / f"{kind}_batch_{next_attempt:06d}_{end - 1:06d}.npz"
        _save_batch(path, results, partitions)
        next_attempt = end

    success_fraction = loaded.successful / max(1, len(loaded.audit))
    if success_fraction < protocol.minimum_success_fraction:
        raise RuntimeError(
            f"{kind} success fraction {success_fraction:.3f} is below "
            f"{protocol.minimum_success_fraction:.3f}"
        )
    return loaded


def threshold_bootstrap(
    y: np.ndarray,
    probability: np.ndarray,
    groups: np.ndarray,
    method: str,
    protocol: Protocol,
) -> pd.DataFrame:
    return core.grouped_threshold_bootstrap(
        y,
        probability,
        groups,
        method=method,
        n_replicates=protocol.threshold_replicates,
        random_state=protocol.seed + 41_000,
    )


def leave_one_study_out_influence(
    data: DataBundle,
    design: ContrastDesign,
    protocol: Protocol,
    canonical: CanonicalResult,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fixed-C leave-one-study-out influence on supported contrasts."""

    unique = np.asarray(pd.unique(data.groups), dtype=object)

    def worker(study: str) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
        keep = data.groups != study
        model = core.fit_converged_l2(
            data.X["Training"].loc[keep].reset_index(drop=True),
            data.y["Training"][keep],
            canonical.selected_c,
            data.numeric_features,
            data.categorical_features,
            **_pipeline_kwargs(data, protocol),
        )
        values = extract_contrasts(model, design)
        valid = _contrast_presence(data.frames["Training"].loc[keep], design)
        values[~valid] = np.nan
        audit = {
            "Omitted_Study": str(study),
            "Retained_N": int(keep.sum()),
            "Retained_Positive_N": int(data.y["Training"][keep].sum()),
            **core.logistic_fit_audit(model),
        }
        return audit, values, valid

    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=protocol.n_jobs)(delayed(worker)(str(study)) for study in unique)
    audit = pd.DataFrame([item[0] for item in results])
    rows = []
    for audit_row, values, valid in results:
        for index, term in design.table.iterrows():
            rows.append(
                {
                    "Omitted_Study": audit_row["Omitted_Study"],
                    **term.to_dict(),
                    "Log_Odds_Contrast": float(values[index]) if np.isfinite(values[index]) else np.nan,
                    "Odds_Ratio": float(np.exp(values[index])) if np.isfinite(values[index]) else np.nan,
                    "Valid_Level_Presence": bool(valid[index]),
                }
            )
    return pd.DataFrame(rows), audit


def nested_internal_external_validation(
    data: DataBundle,
    protocol: Protocol,
    objective: str,
    threshold_method: str,
    design: ContrastDesign | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Nested internal--external validation with studies as the outer units.

    The inner LOSO analysis chooses C and the operating threshold using only the
    remaining studies.  The outer study is then predicted once.  Aggregating the
    16 outer predictions avoids using the same OOF vector for both tuning and
    performance estimation.
    """

    unique_studies = np.asarray(pd.unique(data.groups), dtype=object)

    def outer_worker(study: str) -> dict[str, Any]:
        outer_test = data.groups == study
        outer_train = ~outer_test
        X_train = data.X["Training"].loc[outer_train].reset_index(drop=True)
        y_train = data.y["Training"][outer_train]
        groups_train = data.groups[outer_train]
        (
            selected_c,
            effective_c,
            inner_oof,
            scores,
            fold_audit,
            fit_audit,
            boundary,
        ) = tune_c_loso(
            X_train,
            y_train,
            groups_train,
            data,
            protocol,
            objective,
            level=f"Nested inner LOSO excluding {study}",
        )
        threshold = core.select_threshold(
            y_train, inner_oof, method=threshold_method
        ).threshold
        model = core.fit_converged_l2(
            X_train,
            y_train,
            effective_c,
            data.numeric_features,
            data.categorical_features,
            **_pipeline_kwargs(data, protocol),
        )
        positions = np.flatnonzero(outer_test)
        probability = model.predict_proba(
            data.X["Training"].loc[outer_test]
        )[:, 1]
        categorical_extrapolation = []
        for feature in data.categorical_features:
            retained = set(X_train[feature].astype(str))
            held_out = sorted(set(data.X["Training"].loc[outer_test, feature].astype(str)) - retained)
            for level in held_out:
                categorical_extrapolation.append(
                    {"Omitted_Study": study, "Feature": feature, "Unseen_Level": level}
                )
        if design is None:
            jackknife_values = np.empty(0, dtype=float)
            jackknife_valid = np.empty(0, dtype=bool)
        else:
            jackknife_values = extract_contrasts(model, design)
            jackknife_valid = _contrast_presence(
                data.frames["Training"].loc[outer_train], design
            )
            jackknife_values[~jackknife_valid] = np.nan
        return {
            "study": study,
            "positions": positions,
            "outcome": data.y["Training"][outer_test],
            "probability": probability,
            "threshold": float(threshold),
            "selected_c": float(selected_c),
            "effective_c": float(effective_c),
            "boundary": bool(boundary),
            "scores": scores,
            "fold_audit": fold_audit,
            "fit_audit": fit_audit,
            "extrapolation": categorical_extrapolation,
            "final_iterations": int(core.logistic_fit_audit(model)["Iterations"]),
            "jackknife_values": jackknife_values,
            "jackknife_valid": jackknife_valid,
        }

    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=protocol.n_jobs, verbose=0)(
            delayed(outer_worker)(str(study)) for study in unique_studies
        )

    prediction_rows, tuning_rows, extrapolation_rows, jackknife_rows = [], [], [], []
    score_tables = []
    for result in results:
        for position, outcome, probability in zip(
            result["positions"], result["outcome"], result["probability"]
        ):
            prediction_rows.append(
                {
                    "Row_Position": int(position),
                    "Record_ID": str(data.frames["Training"].iloc[position]["Record_ID"]),
                    "Study_ID": result["study"],
                    "Outcome": int(outcome),
                    "Probability": float(probability),
                    "Threshold": result["threshold"],
                    "Predicted_Class": int(probability >= result["threshold"]),
                }
            )
        tuning_rows.append(
            {
                "Omitted_Study": result["study"],
                "Selected_C": result["selected_c"],
                "Effective_C": result["effective_c"],
                "Threshold": result["threshold"],
                "Boundary_Expanded": result["boundary"],
                "Final_Iterations": result["final_iterations"],
                "Inner_Studies": int(result["fold_audit"]["Test_Group_IDs"].size),
                "Inner_Fits": len(result["fit_audit"]),
            }
        )
        score = result["scores"].copy()
        score.insert(0, "Omitted_Study", result["study"])
        score_tables.append(score)
        extrapolation_rows.extend(result["extrapolation"])
        if design is not None:
            for index, term in design.table.iterrows():
                value = result["jackknife_values"][index]
                jackknife_rows.append(
                    {
                        "Omitted_Study": result["study"],
                        **term.to_dict(),
                        "Log_Odds_Contrast": float(value) if np.isfinite(value) else np.nan,
                        "Valid_Level_Presence": bool(result["jackknife_valid"][index]),
                    }
                )

    predictions = pd.DataFrame(prediction_rows).sort_values("Row_Position").reset_index(drop=True)
    if predictions["Row_Position"].tolist() != list(range(len(data.X["Training"]))):
        raise AssertionError("Nested internal-external predictions do not cover every row exactly once")

    def classification_metrics(frame: pd.DataFrame) -> dict[str, Any]:
        y = frame["Outcome"].to_numpy(dtype=int)
        probability = frame["Probability"].to_numpy(dtype=float)
        predicted = frame["Predicted_Class"].to_numpy(dtype=int)
        tp = int(np.sum((y == 1) & (predicted == 1)))
        fp = int(np.sum((y == 0) & (predicted == 1)))
        tn = int(np.sum((y == 0) & (predicted == 0)))
        fn = int(np.sum((y == 1) & (predicted == 0)))
        result: dict[str, Any] = {
            "N": len(frame),
            "Positive_N": int(y.sum()),
            "Prevalence": float(y.mean()),
            "ROC_AUC": float(roc_auc_score(y, probability)) if np.unique(y).size == 2 else np.nan,
            "PR_AUC": float(average_precision_score(y, probability)) if np.unique(y).size == 2 else np.nan,
            "Brier_Score": float(brier_score_loss(y, probability)),
            "Log_Loss": float(log_loss(y, probability, labels=[0, 1])),
            "Accuracy": float(np.mean(y == predicted)),
            "Recall": tp / (tp + fn) if tp + fn else np.nan,
            "Precision": tp / (tp + fp) if tp + fp else np.nan,
            "Specificity": tn / (tn + fp) if tn + fp else np.nan,
            "TP": tp,
            "FP": fp,
            "TN": tn,
            "FN": fn,
        }
        if np.unique(y).size == 2:
            try:
                intercept, slope = core.calibration_intercept_slope(y, probability)
            except Exception:
                intercept, slope = np.nan, np.nan
            result["Calibration_Intercept"] = intercept
            result["Calibration_Slope"] = slope
        else:
            result["Calibration_Intercept"] = np.nan
            result["Calibration_Slope"] = np.nan
        return result

    performance_rows = [
        {"Scope": "Pooled nested internal-external", "Study_ID": "ALL", **classification_metrics(predictions)}
    ]
    for study, frame in predictions.groupby("Study_ID", sort=True):
        performance_rows.append(
            {"Scope": "Per-study outer fold", "Study_ID": study, **classification_metrics(frame)}
        )
    return (
        predictions,
        pd.DataFrame(performance_rows),
        pd.DataFrame(tuning_rows),
        pd.DataFrame(extrapolation_rows),
        pd.DataFrame(jackknife_rows),
    )


def bca_contrast_intervals(
    canonical: CanonicalResult,
    design: ContrastDesign,
    full: BootstrapResult,
    pipeline_jackknife: pd.DataFrame,
) -> pd.DataFrame:
    """Supplementary study-jackknife BCa intervals on the log-odds scale."""

    audit, bootstrap, valid, _ = _successful_view(full)
    rows = []
    for index, term in design.table.iterrows():
        sample = bootstrap[:, index]
        sample = sample[np.isfinite(sample) & valid[:, index]]
        point = float(canonical.point_contrasts.iloc[index]["Log_Odds_Contrast"])
        jackknife = pipeline_jackknife.loc[
            pipeline_jackknife["Term_ID"].eq(term["Term_ID"])
            & pipeline_jackknife["Valid_Level_Presence"].fillna(False),
            "Log_Odds_Contrast",
        ].dropna().to_numpy(float)
        row = {
            "Term_ID": term["Term_ID"],
            "Bootstrap_Valid_N": len(sample),
            "Jackknife_Valid_N": len(jackknife),
            "BCa_Lower_Log_OR": np.nan,
            "BCa_Upper_Log_OR": np.nan,
            "BCa_Lower_OR": np.nan,
            "BCa_Upper_OR": np.nan,
            "Bias_Correction_z0": np.nan,
            "Acceleration": np.nan,
            "Adjusted_Lower_Quantile": np.nan,
            "Adjusted_Upper_Quantile": np.nan,
            "BCa_Status": "insufficient_support",
        }
        if len(sample) >= 200 and len(jackknife) >= 8:
            proportion = (np.sum(sample < point) + 0.5 * np.sum(sample == point)) / len(sample)
            proportion = np.clip(proportion, 1 / (2 * len(sample)), 1 - 1 / (2 * len(sample)))
            z0 = float(norm.ppf(proportion))
            mean_jackknife = float(np.mean(jackknife))
            deviations = mean_jackknife - jackknife
            denominator = 6.0 * float(np.sum(deviations**2) ** 1.5)
            acceleration = float(np.sum(deviations**3) / denominator) if denominator > 0 else 0.0
            adjusted = []
            for alpha in (0.025, 0.975):
                z_alpha = float(norm.ppf(alpha))
                denominator_alpha = 1 - acceleration * (z0 + z_alpha)
                adjusted_alpha = norm.cdf(
                    z0 + (z0 + z_alpha) / denominator_alpha
                )
                adjusted.append(float(np.clip(adjusted_alpha, 0, 1)))
            lower_q, upper_q = sorted(adjusted)
            lower, upper = np.quantile(sample, [lower_q, upper_q])
            row.update(
                {
                    "BCa_Lower_Log_OR": float(lower),
                    "BCa_Upper_Log_OR": float(upper),
                    "BCa_Lower_OR": float(np.exp(lower)),
                    "BCa_Upper_OR": float(np.exp(upper)),
                    "Bias_Correction_z0": z0,
                    "Acceleration": acceleration,
                    "Adjusted_Lower_Quantile": lower_q,
                    "Adjusted_Upper_Quantile": upper_q,
                    "BCa_Status": (
                        "ok"
                        if len(jackknife)
                        == len(pd.unique(pipeline_jackknife["Omitted_Study"]))
                        else "reduced_jackknife_support"
                    ),
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_contrasts(
    design: ContrastDesign,
    canonical: CanonicalResult,
    full: BootstrapResult,
    conditional: BootstrapResult,
    row: BootstrapResult,
) -> pd.DataFrame:
    result = canonical.point_contrasts.copy()
    for label, run in (
        ("Full_Pipeline_Study", full),
        ("Conditional_Study", conditional),
        ("Naive_Row", row),
    ):
        audit, values, valid, _ = _successful_view(run)
        for index in range(len(design.table)):
            sample = values[:, index]
            sample = sample[np.isfinite(sample) & valid[:, index]]
            result.loc[index, f"{label}_Valid_N"] = len(sample)
            result.loc[index, f"{label}_Valid_Fraction"] = len(sample) / max(1, len(audit))
            if len(sample):
                lower, median, upper = np.quantile(sample, [0.025, 0.5, 0.975])
                result.loc[index, f"{label}_Lower_Log_OR"] = lower
                result.loc[index, f"{label}_Median_Log_OR"] = median
                result.loc[index, f"{label}_Upper_Log_OR"] = upper
                result.loc[index, f"{label}_Lower_OR"] = np.exp(lower)
                result.loc[index, f"{label}_Median_OR"] = np.exp(median)
                result.loc[index, f"{label}_Upper_OR"] = np.exp(upper)
                point = float(result.loc[index, "Log_Odds_Contrast"])
                result.loc[index, f"{label}_Sign_Stability"] = (
                    np.mean(sample > 0) if point > 0 else np.mean(sample < 0)
                )
    return result


def prediction_stability_tables(
    data: DataBundle,
    canonical: CanonicalResult,
    full: BootstrapResult,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Observation-level bands, replicate calibration/performance, and classifications."""

    audit, _, _, predictions = _successful_view(full)
    observation_rows = []
    performance_rows = []
    calibration_rows = []
    for label in ("Training", "Internal", "External"):
        matrix = predictions[label].astype(float)
        canonical_probability = canonical.partition_probabilities[label]
        bootstrap_thresholds = audit["Threshold"].to_numpy(dtype=float)
        fixed_classes = matrix >= canonical.threshold
        varying_classes = matrix >= bootstrap_thresholds[:, None]
        canonical_classes = canonical_probability >= canonical.threshold
        lower, median, upper = np.quantile(matrix, [0.025, 0.5, 0.975], axis=0)
        mape = np.mean(np.abs(matrix - canonical_probability[None, :]), axis=0)
        fixed_change = np.mean(fixed_classes != canonical_classes[None, :], axis=0)
        varying_change = np.mean(varying_classes != canonical_classes[None, :], axis=0)
        frame = data.frames[label]
        for position in range(len(frame)):
            observation_rows.append(
                {
                    "Partition": label,
                    "Row_Position": position,
                    "Record_ID": str(frame.iloc[position]["Record_ID"]),
                    "Study_ID": str(frame.iloc[position]["Study_ID"]),
                    "Outcome": int(data.y[label][position]),
                    "Canonical_Probability": float(canonical_probability[position]),
                    "Bootstrap_Lower": float(lower[position]),
                    "Bootstrap_Median": float(median[position]),
                    "Bootstrap_Upper": float(upper[position]),
                    "MAPE": float(mape[position]),
                    "Fixed_Threshold_Classification_Instability": float(fixed_change[position]),
                    "Pipeline_Threshold_Classification_Instability": float(varying_change[position]),
                }
            )
        for replicate in range(len(audit)):
            values = matrix[replicate]
            metrics = _safe_performance(data.y[label], values, canonical.threshold)
            performance_rows.append(
                {
                    "Partition": label,
                    "Replicate": int(audit.iloc[replicate]["Replicate"]),
                    "Threshold_Mode": "Fixed canonical",
                    **metrics,
                }
            )
            intercept = metrics.get("Calibration_Intercept", np.nan)
            slope = metrics.get("Calibration_Slope", np.nan)
            calibration_rows.append(
                {
                    "Partition": label,
                    "Replicate": int(audit.iloc[replicate]["Replicate"]),
                    "Calibration_Intercept": intercept,
                    "Calibration_Slope": slope,
                }
            )
    observations = pd.DataFrame(observation_rows)
    performance = pd.DataFrame(performance_rows)
    calibration = pd.DataFrame(calibration_rows)
    summary = (
        observations.groupby("Partition", as_index=False)
        .agg(
            Average_MAPE=("MAPE", "mean"),
            Median_MAPE=("MAPE", "median"),
            Mean_95pct_Band_Width=("Bootstrap_Upper", lambda values: np.nan),
            Fixed_Threshold_Classification_Instability=(
                "Fixed_Threshold_Classification_Instability",
                "mean",
            ),
            Pipeline_Threshold_Classification_Instability=(
                "Pipeline_Threshold_Classification_Instability",
                "mean",
            ),
        )
    )
    widths = (
        observations.assign(_width=observations["Bootstrap_Upper"] - observations["Bootstrap_Lower"])
        .groupby("Partition")["_width"]
        .mean()
    )
    summary["Mean_95pct_Band_Width"] = summary["Partition"].map(widths)
    return observations, summary, performance, calibration


def decision_curve_table(
    data: DataBundle,
    canonical: CanonicalResult,
    full: BootstrapResult,
    *,
    thresholds: Iterable[float] = np.linspace(0.05, 0.75, 71),
    max_models: int = 200,
) -> pd.DataFrame:
    """Exploratory decision-curve instability on untouched partitions."""

    audit, _, _, predictions = _successful_view(full)
    selected = np.linspace(0, max(0, len(audit) - 1), min(max_models, len(audit)), dtype=int)
    rows = []
    for label in ("Internal", "External"):
        y = data.y[label]
        n = len(y)
        matrices = predictions[label][selected]
        for model_index, probability in zip(selected, matrices):
            for threshold in thresholds:
                predicted = probability >= threshold
                tp = int(np.sum(predicted & (y == 1)))
                fp = int(np.sum(predicted & (y == 0)))
                net_benefit = tp / n - fp / n * threshold / (1 - threshold)
                rows.append(
                    {
                        "Partition": label,
                        "Replicate": int(audit.iloc[model_index]["Replicate"]),
                        "Risk_Threshold": float(threshold),
                        "Net_Benefit": float(net_benefit),
                    }
                )
    return pd.DataFrame(rows)


__all__ = [
    "BootstrapResult",
    "CanonicalResult",
    "ContrastDesign",
    "DataBundle",
    "Protocol",
    "build_contrasts",
    "bca_contrast_intervals",
    "decision_curve_table",
    "extract_contrasts",
    "fit_canonical",
    "leave_one_study_out_influence",
    "load_data",
    "nested_internal_external_validation",
    "prediction_stability_tables",
    "run_bootstrap",
    "summarize_contrasts",
    "threshold_bootstrap",
    "tune_c_loso",
]
