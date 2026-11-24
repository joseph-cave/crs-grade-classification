"""Derive model-facing architecture and exposure features from source labels."""

from __future__ import annotations


# Serialization identifier used by saved model artifacts.
DERIVED_FEATURE_SCHEMA_VERSION = "crs-derived-features-v1"

ARCHITECTURE_SOURCE_COLUMN = "Drug_Molecular_Format"
ARCHITECTURE_FEATURE_COLUMN = "Drug_Architecture_Class"
DRUG_ARCHITECTURE_CLASS_MAP = {
    "BiTE tandem scFv": "Fc-free fragment-based",
    "DART (1+1)": "Fc-free fragment-based",
    "Fab-scFv fusion": "Fc-free fragment-based",
    "Tandem scFv + HSA-binding sdAb": "Fc-free fragment-based",
    "mRNA-encoded tandem scFv + HSA-binding VHH": "Fc-free fragment-based",
    "LP-DART-Fc (1+1)": "Fc-fusion fragment-based",
    "HLE BiTE-Fc (1+1)": "Fc-fusion fragment-based",
    "DuoBody IgG1-like (1+1)": "Full-length IgG-like",
    "DuoBody IgG4-like (1+1)": "Full-length IgG-like",
    "XmAb bottle-opener IgG-like (1+1)": "Full-length IgG-like",
    "Veloci-Bi IgG4-like (1+1)": "Full-length IgG-like",
    "Knobs-into-holes IgG1 (1+1)": "Full-length IgG-like",
    "Knobs-into-holes TDB IgG1 (1+1)": "Full-length IgG-like",
    "Azymetric IgG1-scFv (1+1)": "Full-length IgG-like",
    "IgG2Δa full-length bispecific (1+1)": "Full-length IgG-like",
    "IgGsc (2+2)": "Full-length IgG-like",
    "BEAT trispecific IgG-like (1+1+1)": "Full-length IgG-like",
    "CrossMab TCB (2+1)": "Full-length IgG-like",
    "Head-to-tail TCB (2+1)": "Full-length IgG-like",
}

EXPOSURE_SOURCE_COLUMN = "Drug_Exposure_Mode"
EXPOSURE_FEATURE_COLUMN = "Drug_Exposure_Pattern"
DRUG_EXPOSURE_PATTERN_MAP = {
    "Continuous IV infusion": "Continuous or sustained delivery",
    "In-vivo expression following LNP dosing": "Continuous or sustained delivery",
    "Intermittent dosing": "Intermittent administration",
}

DERIVED_FEATURE_SOURCES = {
    ARCHITECTURE_FEATURE_COLUMN: ARCHITECTURE_SOURCE_COLUMN,
    EXPOSURE_FEATURE_COLUMN: EXPOSURE_SOURCE_COLUMN,
}


def _map_exact_labels(frame, source_column, output_column, mapping, dataset_name):
    if source_column not in frame.columns:
        raise KeyError(
            f"{dataset_name} is missing source column {source_column!r} required "
            f"to derive {output_column!r}."
        )

    source = frame[source_column].astype("string").str.strip()
    missing_source = source.isna() | source.eq("")
    mapped = source.map(mapping)
    invalid = missing_source | mapped.isna()
    if invalid.any():
        observed = sorted(
            {"<MISSING>" if value is None else str(value) for value in source[invalid].tolist()}
        )
        raise ValueError(
            f"Unmapped {source_column} labels in {dataset_name}: {observed}. "
            "Update the mapping before model fitting."
        )
    frame[output_column] = mapped.astype("string")


def add_derived_model_features(frame, dataset_name="CRS data"):
    """Return a copy with derived architecture and exposure features."""
    prepared = frame.copy()
    _map_exact_labels(
        prepared,
        ARCHITECTURE_SOURCE_COLUMN,
        ARCHITECTURE_FEATURE_COLUMN,
        DRUG_ARCHITECTURE_CLASS_MAP,
        dataset_name,
    )
    _map_exact_labels(
        prepared,
        EXPOSURE_SOURCE_COLUMN,
        EXPOSURE_FEATURE_COLUMN,
        DRUG_EXPOSURE_PATTERN_MAP,
        dataset_name,
    )
    return prepared
