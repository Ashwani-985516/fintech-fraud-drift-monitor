import unittest

import numpy as np
import pandas as pd

from drift_monitor import (
    build_drift_summary,
    calculate_psi,
    drift_status,
    simulate_drifted_production_data,
)
from predictor import FraudPredictor


class DriftMonitorTests(unittest.TestCase):
    def test_identical_distributions_have_no_drift(self):
        values = np.array([1.0, 2.0, 3.0, np.nan, 4.0])

        self.assertAlmostEqual(calculate_psi(values, values), 0.0)
        self.assertEqual(drift_status(0.0999), "No Drift (Healthy)")

    def test_shifted_distribution_is_significant(self):
        reference = np.zeros(100)
        current = np.ones(100)

        psi = calculate_psi(reference, current)

        self.assertGreaterEqual(psi, 0.25)
        self.assertEqual(drift_status(psi), "Significant Drift (Retrain Model!)")

    def test_status_threshold_boundaries(self):
        self.assertEqual(drift_status(0.10), "Moderate Drift (Monitor)")
        self.assertEqual(
            drift_status(0.25), "Significant Drift (Retrain Model!)"
        )

    def test_simulation_shifts_features_and_summary_includes_score_psi(self):
        reference = pd.DataFrame(
            {
                "TransactionAmt": np.linspace(1.0, 5.0, 100),
                "dist1": np.linspace(0.0, 10.0, 100),
                "C1": np.arange(100, dtype="float64"),
                "C2": np.arange(100, dtype="float64"),
                "D1": np.linspace(5.0, 15.0, 100),
            }
        )
        current = simulate_drifted_production_data(reference)
        summary = build_drift_summary(
            reference,
            current,
            np.linspace(0.01, 0.5, 100),
            np.linspace(0.1, 0.9, 100),
        )

        self.assertAlmostEqual(
            current["TransactionAmt"].iloc[0] - reference["TransactionAmt"].iloc[0],
            0.45,
        )
        self.assertEqual(len(summary), 6)
        self.assertIn("Fraud Probability Score", summary["Feature"].tolist())

    def test_psi_rejects_non_numeric_values(self):
        with self.assertRaises(ValueError):
            calculate_psi([1, 2], [1, "invalid"])

    def test_predictor_uses_short_risk_labels(self):
        predictor = FraudPredictor.__new__(FraudPredictor)
        predictor.threshold = 0.60

        self.assertEqual(predictor._risk_level(0.20), "LOW RISK")
        self.assertEqual(predictor._risk_level(0.35), "MEDIUM RISK")
        self.assertEqual(predictor._risk_level(0.60), "HIGH RISK")

    def test_batch_predictions_use_short_risk_labels(self):
        class IdentityPreprocessor:
            @staticmethod
            def transform(data):
                return data

        class FixedProbabilityModel:
            @staticmethod
            def predict_proba(data):
                return np.array([[0.8, 0.2], [0.6, 0.4], [0.4, 0.6]])

        predictor = FraudPredictor.__new__(FraudPredictor)
        predictor.threshold = 0.60
        predictor.preprocessor = IdentityPreprocessor()
        predictor.model = FixedProbabilityModel()
        transactions = pd.DataFrame(
            {column: [0, 0, 0] for column in predictor.REQUIRED_BATCH_COLUMNS}
        )

        results = predictor.predict_batch(transactions)

        self.assertEqual(
            results["risk_level"].tolist(),
            ["LOW RISK", "MEDIUM RISK", "HIGH RISK"],
        )


if __name__ == "__main__":
    unittest.main()
