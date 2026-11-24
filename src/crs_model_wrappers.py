"""Reusable estimator wrappers for the CRS classification workflow."""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier


class FoldLocalEarlyStoppingClassifier(ClassifierMixin, BaseEstimator):
    """Select boosting iterations on a fold-local validation split."""

    def __init__(self, estimator, validation_size=0.10, random_state=3):
        self.estimator = estimator
        self.validation_size = validation_size
        self.random_state = random_state

    @staticmethod
    def _best_iteration(fitted_estimator):
        if isinstance(fitted_estimator, CatBoostClassifier):
            best_iteration = fitted_estimator.get_best_iteration()
            if best_iteration is not None and best_iteration >= 0:
                return int(best_iteration) + 1
            tree_count = getattr(fitted_estimator, "tree_count_", None)
            return int(tree_count) if tree_count else None

        if isinstance(fitted_estimator, XGBClassifier):
            try:
                best_iteration = fitted_estimator.best_iteration
            except (AttributeError, ValueError):
                best_iteration = None
            return int(best_iteration) + 1 if best_iteration is not None else None

        return None

    @staticmethod
    def _freeze_iterations(estimator, iteration_count):
        if isinstance(estimator, CatBoostClassifier):
            params = estimator.get_params().copy()
            params.pop("early_stopping_rounds", None)
            if iteration_count is not None:
                params["iterations"] = max(1, int(iteration_count))
            params["use_best_model"] = False
            return CatBoostClassifier(**params)

        if isinstance(estimator, XGBClassifier):
            params = estimator.get_params().copy()
            params.pop("early_stopping_rounds", None)
            if iteration_count is not None:
                params["n_estimators"] = max(1, int(iteration_count))
            return XGBClassifier(**params)

        return clone(estimator)

    @staticmethod
    def _row_slice(data, positions):
        if hasattr(data, "iloc"):
            return data.iloc[positions]
        return data[positions]

    def fit(self, X, y):
        y_series = pd.Series(np.asarray(y), index=getattr(X, "index", None))
        stratify = y_series if y_series.nunique() > 1 else None
        fit_positions, es_positions = train_test_split(
            np.arange(len(y_series)),
            test_size=self.validation_size,
            shuffle=True,
            stratify=stratify,
            random_state=self.random_state,
        )

        X_fit = self._row_slice(X, fit_positions)
        X_es = self._row_slice(X, es_positions)
        y_fit = y_series.iloc[fit_positions]
        y_es = y_series.iloc[es_positions]

        provisional = clone(self.estimator)
        fit_kwargs = {"eval_set": [(X_es, y_es)]}
        if isinstance(provisional, (CatBoostClassifier, XGBClassifier)):
            fit_kwargs["verbose"] = False
        try:
            provisional.fit(X_fit, y_fit, **fit_kwargs)
        except TypeError:
            fit_kwargs.pop("verbose", None)
            provisional.fit(X_fit, y_fit, **fit_kwargs)

        self.best_iteration_count_ = self._best_iteration(provisional)
        self.estimator_ = self._freeze_iterations(
            self.estimator,
            self.best_iteration_count_,
        )
        self.estimator_.fit(X, y_series)
        self.classes_ = np.asarray(self.estimator_.classes_)
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(
            getattr(X, "columns", np.arange(X.shape[1])),
            dtype=object,
        )
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def get_feature_names_out(self):
        return self.feature_names_in_.copy()
