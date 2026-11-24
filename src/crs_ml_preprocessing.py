"""Reusable preprocessing components for the CRS classification notebooks."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder


class LeastFrequentDropOneHotEncoder(TransformerMixin, BaseEstimator):
    """One-hot encode with a deterministic reference category.

    ``"Unknown"`` is preferred as the reference; otherwise the least-frequent
    observed level is dropped, with string ordering used to break ties. Unseen
    levels are encoded as all-zero indicator blocks.
    """

    def __init__(self, handle_unknown="ignore"):
        self.handle_unknown = handle_unknown

    @staticmethod
    def _frame(values, columns=None):
        if isinstance(values, pd.DataFrame):
            return values.copy()
        return pd.DataFrame(values, columns=columns)

    @staticmethod
    def _drop_value(counts):
        """Select the observed reference label using the configured policy."""
        if "Unknown" in counts.index:
            return "Unknown"

        tied = counts[counts.eq(counts.min())].index.tolist()
        return sorted(tied, key=lambda value: str(value))[0]

    def fit(self, X, y=None):
        frame = self._frame(X)
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)

        drop_values = []
        for column in frame.columns:
            counts = frame[column].value_counts(dropna=False)
            # Ignore declared categorical levels absent from the fitted data.
            counts = counts[counts.gt(0)]
            drop_values.append(self._drop_value(counts))

        kwargs = {
            "drop": np.asarray(drop_values, dtype=object),
            "handle_unknown": self.handle_unknown,
        }
        try:
            self.encoder_ = OneHotEncoder(sparse_output=False, **kwargs)
        except TypeError:  # Support the alternate OneHotEncoder keyword.
            self.encoder_ = OneHotEncoder(sparse=False, **kwargs)
        self.encoder_.fit(frame)
        self.dropped_category_by_feature_ = dict(
            zip(self.feature_names_in_.tolist(), drop_values)
        )
        return self

    def transform(self, X):
        frame = self._frame(X, columns=self.feature_names_in_)
        if list(frame.columns) != list(self.feature_names_in_):
            raise ValueError("Categorical columns do not match the fitted encoder.")
        return self.encoder_.transform(frame)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = self.feature_names_in_
        return self.encoder_.get_feature_names_out(input_features)
