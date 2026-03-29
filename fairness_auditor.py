"""
fairness_auditor.py
-------------------
Ethical goal: Fairness / Non-Discrimination
-----------------------------------------------------------------------
Audits model predictions for demographic disparities.

Computes AUC-ROC and False Negative Rate (FNR) per subgroup (age, sex)
and fires an alert when the performance gap between any two groups
exceeds the defined threshold.

This operationalises the principle of equalised odds — the model's
error rates should be approximately consistent across protected groups
(Morley et al., 2021; Amal et al., 2022).
"""

import numpy as np
from sklearn.metrics import roc_auc_score

# Maximum allowable gap in AUC-ROC between any two subgroups.
# If exceeded, a fairness alert is raised.
AUC_GAP_THRESHOLD = 0.05

# Maximum allowable gap in False Negative Rate between any two subgroups.
FNR_GAP_THRESHOLD = 0.10

# Age brackets used for subgroup stratification
AGE_GROUPS = {
    "0-29":  (0,  29),
    "30-49": (30, 49),
    "50-69": (50, 69),
    "70+":   (70, 120),
}


def assign_age_group(age: int) -> str:
    """Map a numeric age to one of the predefined age group labels."""
    for label, (low, high) in AGE_GROUPS.items():
        if low <= age <= high:
            return label
    return "unknown"


def compute_fnr(y_true: np.ndarray, y_pred_binary: np.ndarray) -> float:
    """
    False Negative Rate = FN / (FN + TP)
    The proportion of actual positives the model missed.
    """
    fn = np.sum((y_true == 1) & (y_pred_binary == 0))
    tp = np.sum((y_true == 1) & (y_pred_binary == 1))
    denominator = fn + tp
    return float(fn / denominator) if denominator > 0 else 0.0


def audit_subgroup(y_true: np.ndarray, y_scores: np.ndarray,
                   threshold: float = 0.5) -> dict:
    """
    Compute AUC-ROC and FNR for a single subgroup.

    Args:
        y_true:    Binary ground truth labels (0 = negative, 1 = positive).
        y_scores:  Model predicted probabilities.
        threshold: Decision threshold for converting probabilities to binary predictions.

    Returns:
        dict with 'auc', 'fnr', and 'n' (sample count).
    """
    if len(y_true) < 2 or len(np.unique(y_true)) < 2:
        # Cannot compute AUC with fewer than 2 classes present
        return {"auc": None, "fnr": None, "n": len(y_true), "note": "insufficient data"}

    auc = roc_auc_score(y_true, y_scores)
    y_pred_binary = (y_scores >= threshold).astype(int)
    fnr = compute_fnr(y_true, y_pred_binary)

    return {"auc": round(auc, 4), "fnr": round(fnr, 4), "n": int(len(y_true))}


def run_fairness_audit(records: list, label_key: str = "label",
                       score_key: str = "confidence") -> dict:
    """
    Full fairness audit over a dataset of prediction records.

    Args:
        records:   List of dicts. Each must contain:
                     - label_key:  ground truth (0 or 1)
                     - score_key:  model confidence (0.0–1.0)
                     - 'age':      patient age (int)
                     - 'sex':      'M' or 'F'
        label_key: Key name for ground truth labels.
        score_key: Key name for model confidence scores.

    Returns:
        Audit report dict with per-subgroup metrics and alert flags.
    """
    alerts = []
    report = {"by_sex": {}, "by_age": {}, "alerts": []}

    # ── Stratify by sex ─────────────────────────────────────────────────────
    for sex_label in ["M", "F"]:
        subset = [r for r in records if r.get("sex") == sex_label]
        if not subset:
            continue
        y_true  = np.array([r[label_key] for r in subset])
        y_scores = np.array([r[score_key] for r in subset])
        report["by_sex"][sex_label] = audit_subgroup(y_true, y_scores)

    # ── Stratify by age group ────────────────────────────────────────────────
    for group_label in AGE_GROUPS:
        subset = [r for r in records if assign_age_group(r.get("age", -1)) == group_label]
        if not subset:
            continue
        y_true  = np.array([r[label_key] for r in subset])
        y_scores = np.array([r[score_key] for r in subset])
        report["by_age"][group_label] = audit_subgroup(y_true, y_scores)

    # ── Check for AUC gaps across sex groups ────────────────────────────────
    sex_aucs = {
        s: v["auc"] for s, v in report["by_sex"].items() if v.get("auc") is not None
    }
    if len(sex_aucs) == 2:
        gap = abs(sex_aucs["M"] - sex_aucs["F"])
        if gap > AUC_GAP_THRESHOLD:
            alerts.append(
                f"SEX FAIRNESS ALERT: AUC gap between M ({sex_aucs['M']}) "
                f"and F ({sex_aucs['F']}) is {gap:.4f} — exceeds threshold {AUC_GAP_THRESHOLD}."
            )

    # ── Check for AUC gaps across age groups ────────────────────────────────
    age_aucs = {
        g: v["auc"] for g, v in report["by_age"].items() if v.get("auc") is not None
    }
    if len(age_aucs) >= 2:
        auc_values = list(age_aucs.values())
        max_gap = max(auc_values) - min(auc_values)
        worst_group = min(age_aucs, key=age_aucs.get)
        if max_gap > AUC_GAP_THRESHOLD:
            alerts.append(
                f"AGE FAIRNESS ALERT: AUC gap of {max_gap:.4f} across age groups — "
                f"worst performing group: '{worst_group}' (AUC={age_aucs[worst_group]}). "
                f"Exceeds threshold {AUC_GAP_THRESHOLD}."
            )

    # ── Check FNR gaps across sex groups ────────────────────────────────────
    sex_fnrs = {
        s: v["fnr"] for s, v in report["by_sex"].items() if v.get("fnr") is not None
    }
    if len(sex_fnrs) == 2:
        fnr_gap = abs(sex_fnrs.get("M", 0) - sex_fnrs.get("F", 0))
        if fnr_gap > FNR_GAP_THRESHOLD:
            alerts.append(
                f"FNR FAIRNESS ALERT: False Negative Rate gap between sexes is "
                f"{fnr_gap:.4f} — exceeds threshold {FNR_GAP_THRESHOLD}. "
                "Model is missing positives at unequal rates across sexes."
            )

    report["alerts"] = alerts
    report["passed"] = len(alerts) == 0

    # ── Print summary ────────────────────────────────────────────────────────
    print("\n[FAIRNESS AUDIT REPORT]")
    print("  By Sex:")
    for sex, metrics in report["by_sex"].items():
        print(f"    {sex}: AUC={metrics.get('auc')}  FNR={metrics.get('fnr')}  n={metrics.get('n')}")
    print("  By Age Group:")
    for group, metrics in report["by_age"].items():
        print(f"    {group}: AUC={metrics.get('auc')}  FNR={metrics.get('fnr')}  n={metrics.get('n')}")
    if alerts:
        print("\n  ⚠ ALERTS:")
        for a in alerts:
            print(f"    → {a}")
    else:
        print("\n   All fairness checks passed.")

    return report


class FairnessAuditor:
    """
    Lightweight wrapper used by pipeline.py to check a single incoming case
    against stored baseline performance gaps from prior audit runs.
    """

    def __init__(self, baseline_gaps: dict = None):
        # In a real deployment, baseline_gaps would be loaded from a prior
        # audit run stored in a config file. We use defaults here.
        self.baseline_gaps = baseline_gaps or {
            "sex_auc_gap": 0.03,
            "age_auc_gap": 0.04,
        }

    def check_single_case(self, prediction: float, metadata: dict) -> tuple:
        """
        Flag if a single case belongs to a subgroup known to have a
        performance gap from baseline audits.

        Returns: (alert: bool, detail: str)
        """
        age_group = assign_age_group(metadata.get("age", -1))
        sex = metadata.get("sex", "unknown")

        # In production this would query live audit stats.
        # Here we simulate: flag the elderly group as underserved based on
        # known dataset imbalances in NIH ChestX-ray14.
        if age_group == "70+" and prediction < 0.6:
            return True, (
                f"Case belongs to age group '70+' — a subgroup with a known "
                f"performance gap in baseline audits. Low confidence prediction "
                f"({prediction:.3f}) warrants additional clinical scrutiny."
            )

        return False, ""


# ── Quick self-test ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import random
    random.seed(42)

    # Simulate 100 prediction records with demographic metadata
    records = []
    for i in range(100):
        age = random.randint(20, 85)
        sex = random.choice(["M", "F"])
        label = random.randint(0, 1)
        # Introduce a deliberate bias: model performs worse on older patients
        base_score = 0.75 if label == 1 else 0.25
        if age >= 70:
            base_score -= 0.15   # simulate degraded performance for elderly
        confidence = min(max(base_score + random.gauss(0, 0.1), 0.01), 0.99)
        records.append({"label": label, "confidence": confidence,
                        "age": age, "sex": sex})

    run_fairness_audit(records)
