import numpy as np
import pandas as pd


class FraudPreprocessor:
    def __init__(self):
        self.numeric_columns_ = []
        self.categorical_columns_ = []
        self.feature_columns_ = []
        self.medians_ = {}
        self.frequency_maps_ = {}
        self.is_fitted_ = False

    @staticmethod
    def _prepare_features(data):
        features = data.copy()
        if "TransactionDT" in features.columns:
            features["TransactionHour"] = (features["TransactionDT"] // 3600) % 24
            features = features.drop(columns="TransactionDT")
        if "TransactionAmt" in features.columns:
            features["TransactionAmt"] = np.log1p(features["TransactionAmt"])
        if "TransactionID" in features.columns:
            features = features.drop(columns="TransactionID")
        return features

    def fit(self, data):
        if data.empty:
            raise ValueError("Cannot fit the preprocessor on an empty dataset.")

        features = self._prepare_features(data)
        self.feature_columns_ = features.columns.tolist()
        self.numeric_columns_ = features.select_dtypes(
            include=["number", "bool"]
        ).columns.tolist()
        self.categorical_columns_ = features.select_dtypes(
            include=["object", "category", "string"]
        ).columns.tolist()

        self.medians_ = {}
        for column in self.numeric_columns_:
            median = features[column].median()
            self.medians_[column] = float(median) if pd.notna(median) else 0.0

        self.frequency_maps_ = {}
        for column in self.categorical_columns_:
            values = features[column].astype(object)
            values = values.where(values.notna(), "unknown").astype(str)
            frequencies = values.value_counts(normalize=True)
            self.frequency_maps_[column] = {
                str(category): float(frequency)
                for category, frequency in frequencies.items()
            }

        self.is_fitted_ = True
        return self

    def transform(self, data):
        if not self.is_fitted_:
            raise ValueError("Preprocessor must be fitted before transform().")

        features = self._prepare_features(data)
        features = features.reindex(columns=self.feature_columns_)

        for column in self.numeric_columns_:
            features[column] = (
                pd.to_numeric(features[column], errors="coerce")
                .fillna(self.medians_[column])
                .astype("float64")
            )

        for column in self.categorical_columns_:
            values = features[column].astype(object)
            values = values.where(values.notna(), "unknown").astype(str)
            features[column] = (
                values.map(self.frequency_maps_[column]).fillna(0.0).astype("float64")
            )

        return features

    def fit_transform(self, data):
        return self.fit(data).transform(data)
