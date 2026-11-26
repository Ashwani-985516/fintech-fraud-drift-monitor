from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fraud_preprocessor import FraudPreprocessor


PROJECT_ROOT = Path(__file__).resolve().parent


class FraudPredictor:
    REQUIRED_BATCH_COLUMNS = {
        "TransactionDT",
        "TransactionAmt",
        "ProductCD",
        "card1",
        "card4",
        "card6",
        "addr1",
        "dist1",
        "P_emaildomain",
        "C1",
        "C2",
        "D1",
    }

    def __init__(
        self,
        model_path=None,
        preprocessor_path=None,
        threshold=0.60,
    ):
        model_path = (
            PROJECT_ROOT / "xgboost_fraud_model.pkl"
            if model_path is None
            else Path(model_path)
        )
        preprocessor_path = (
            PROJECT_ROOT / "preprocessor.pkl"
            if preprocessor_path is None
            else Path(preprocessor_path)
        )
        self.model = joblib.load(model_path)
        self.preprocessor: FraudPreprocessor = joblib.load(preprocessor_path)
        self.threshold = threshold

    def _risk_level(self, fraud_probability: float) -> str:
        if fraud_probability >= self.threshold:
            return "HIGH RISK"
        if fraud_probability >= 0.35:
            return "MEDIUM RISK"
        return "LOW RISK"

    def predict_single(self, transaction_dict: dict) -> dict:
        input_df = pd.DataFrame([transaction_dict])
        processed_df = self.preprocessor.transform(input_df)
        fraud_prob = float(self.model.predict_proba(processed_df)[:, 1][0])
        return {
            "is_fraud": int(fraud_prob >= self.threshold),
            "fraud_probability": round(fraud_prob * 100, 2),
            "risk_level": self._risk_level(fraud_prob),
            "threshold_used": self.threshold,
        }

    def predict_batch(self, transactions: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(transactions, pd.DataFrame):
            raise TypeError("transactions must be a pandas DataFrame.")
        if transactions.empty:
            raise ValueError("Cannot predict an empty transaction DataFrame.")

        missing_columns = sorted(self.REQUIRED_BATCH_COLUMNS - set(transactions.columns))
        if missing_columns:
            raise ValueError(
                "CSV is missing required raw transaction columns: "
                + ", ".join(missing_columns)
            )

        processed = self.preprocessor.transform(transactions)
        probabilities = self.model.predict_proba(processed)[:, 1]

        results = transactions.copy()
        results["fraud_probability"] = np.round(probabilities * 100, 2)
        results["is_fraud"] = (probabilities >= self.threshold).astype(int)
        results["risk_level"] = np.select(
            [
                probabilities >= self.threshold,
                probabilities >= 0.35,
            ],
            [
                "HIGH RISK",
                "MEDIUM RISK",
            ],
            default="LOW RISK",
        )
        return results