import numpy as np
import pandas as pd


DRIFT_FEATURES = ("TransactionAmt", "dist1", "C1", "C2", "D1")
FRAUD_PROBABILITY_FEATURE = "Fraud Probability Score"


def _numeric_array(values, label: str) -> np.ndarray:
    series = pd.Series(values)
    numeric = pd.to_numeric(series, errors="coerce")
    invalid = series.notna() & numeric.isna()
    if invalid.any():
        raise ValueError(f"{label} contains non-numeric values.")
    return numeric.to_numpy(dtype="float64", na_value=np.nan)


def calculate_psi(
    reference,
    current,
    bins: int = 10,
    epsilon: float = 1e-6,
) -> float:
    if isinstance(bins, bool) or not isinstance(bins, (int, np.integer)) or bins < 2:
        raise ValueError("bins must be an integer of at least 2.")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be a positive finite number.")

    reference_values = _numeric_array(reference, "reference")
    current_values = _numeric_array(current, "current")
    if reference_values.size == 0 or current_values.size == 0:
        raise ValueError("Reference and current data must both contain rows.")

    reference_finite = np.isfinite(reference_values)
    if not reference_finite.any():
        raise ValueError("Reference data must contain at least one finite value.")

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    boundaries = np.unique(
        np.quantile(reference_values[reference_finite], quantiles)[1:-1]
    )
    if np.unique(reference_values[reference_finite]).size == 1:
        center = reference_values[reference_finite][0]
        spread = max(abs(center) * 0.1, 0.1)
        boundaries = np.array([center - spread, center + spread])
    value_bin_count = len(boundaries) + 1

    reference_bins = np.searchsorted(
        boundaries, reference_values[reference_finite], side="right"
    )
    current_finite = np.isfinite(current_values)
    current_bins = np.searchsorted(
        boundaries, current_values[current_finite], side="right"
    )
    reference_counts = np.bincount(reference_bins, minlength=value_bin_count)
    current_counts = np.bincount(current_bins, minlength=value_bin_count)

    reference_counts = np.append(
        reference_counts, np.count_nonzero(~reference_finite)
    )
    current_counts = np.append(current_counts, np.count_nonzero(~current_finite))

    bin_count = len(reference_counts)
    reference_proportions = (reference_counts + epsilon) / (
        reference_values.size + epsilon * bin_count
    )
    current_proportions = (current_counts + epsilon) / (
        current_values.size + epsilon * bin_count
    )
    psi = np.sum(
        (current_proportions - reference_proportions)
        * np.log(current_proportions / reference_proportions)
    )
    return float(max(0.0, psi))


def drift_status(psi: float) -> str:
    if not np.isfinite(psi) or psi < 0:
        raise ValueError("PSI must be a non-negative finite number.")
    if psi < 0.10:
        return "No Drift (Healthy)"
    if psi < 0.25:
        return "Moderate Drift (Monitor)"
    return "Significant Drift (Retrain Model!)"


def build_drift_summary(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    reference_scores,
    current_scores,
) -> pd.DataFrame:
    missing_reference = sorted(set(DRIFT_FEATURES) - set(reference.columns))
    missing_current = sorted(set(DRIFT_FEATURES) - set(current.columns))
    if missing_reference or missing_current:
        missing = sorted(set(missing_reference + missing_current))
        raise ValueError("Missing drift features: " + ", ".join(missing))

    reference_probability = _numeric_array(reference_scores, "reference scores")
    current_probability = _numeric_array(current_scores, "current scores")
    if len(reference_probability) != len(reference):
        raise ValueError("Reference score count must match the reference row count.")
    if len(current_probability) != len(current):
        raise ValueError("Current score count must match the current row count.")

    rows = []
    for feature in (*DRIFT_FEATURES, FRAUD_PROBABILITY_FEATURE):
        reference_values = (
            reference_probability
            if feature == FRAUD_PROBABILITY_FEATURE
            else reference[feature]
        )
        current_values = (
            current_probability
            if feature == FRAUD_PROBABILITY_FEATURE
            else current[feature]
        )
        psi = calculate_psi(reference_values, current_values)
        rows.append(
            {
                "Feature": feature,
                "PSI": psi,
                "Status": drift_status(psi),
            }
        )
    return pd.DataFrame(rows)


def simulate_drifted_production_data(reference: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(DRIFT_FEATURES) - set(reference.columns))
    if missing:
        raise ValueError("Missing drift features: " + ", ".join(missing))
    if reference.empty:
        raise ValueError("Reference data contains no rows to simulate.")

    current = reference.copy(deep=True)
    current["TransactionAmt"] = (
        pd.to_numeric(current["TransactionAmt"], errors="raise") + 0.45
    )
    for feature in ("C1", "C2"):
        current[feature] = pd.to_numeric(current[feature], errors="raise") * 1.4 + 0.5
    return current
