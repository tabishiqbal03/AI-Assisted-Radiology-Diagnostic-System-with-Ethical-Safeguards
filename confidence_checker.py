"""
confidence_checker.py
---------------------
Ethical goal: Patient Safety
-----------------------------------------------------------------------
Validates whether the model's confidence is high enough to issue a
diagnostic output without mandatory human review.

If confidence falls below CONFIDENCE_THRESHOLD, the system escalates
the case rather than passing an uncertain prediction downstream.

This directly addresses the deontological principle that the system
must not act in ways that place patients at risk (Morley et al., 2021).
"""

# Minimum confidence required to issue a diagnostic output without escalation.
# Any prediction below this threshold is flagged for human review.
CONFIDENCE_THRESHOLD = 0.70

# A second, lower threshold. Below this the system considers the scan
# ambiguous and records it separately for audit purposes.
AMBIGUITY_THRESHOLD = 0.50


def check_confidence(confidence_score: float) -> dict:
    """
    Evaluate whether a prediction confidence score meets the safety threshold.

    Args:
        confidence_score: Float between 0 and 1 — the model's predicted
                          probability for the top-ranked pathology.

    Returns:
        A dict with:
          - 'escalate' (bool):  True if case must go to human review
          - 'level' (str):      'HIGH', 'MEDIUM', or 'LOW'
          - 'reason' (str):     Human-readable explanation
    """
    if confidence_score >= CONFIDENCE_THRESHOLD:
        return {
            "escalate": False,
            "level": "HIGH",
            "reason": f"Confidence {confidence_score:.3f} meets threshold ({CONFIDENCE_THRESHOLD}). "
                      "Output may proceed to clinical pathway."
        }

    elif confidence_score >= AMBIGUITY_THRESHOLD:
        return {
            "escalate": True,
            "level": "MEDIUM",
            "reason": f"Confidence {confidence_score:.3f} is below threshold ({CONFIDENCE_THRESHOLD}). "
                      "Case escalated for human review — prediction is uncertain."
        }

    else:
        return {
            "escalate": True,
            "level": "LOW",
            "reason": f"Confidence {confidence_score:.3f} is very low (below {AMBIGUITY_THRESHOLD}). "
                      "Case escalated — model is unable to make a reliable assessment."
        }


def validate_batch(predictions: list) -> dict:
    """
    Run confidence checks over a batch of predictions and return a summary.

    Args:
        predictions: List of dicts, each with keys 'image_id' and 'confidence'.

    Returns:
        Summary dict with counts per confidence level and list of escalated cases.
    """
    results = {"HIGH": [], "MEDIUM": [], "LOW": [], "escalated": []}

    for item in predictions:
        image_id = item["image_id"]
        confidence = item["confidence"]
        status = check_confidence(confidence)

        results[status["level"]].append(image_id)
        if status["escalate"]:
            results["escalated"].append({
                "image_id": image_id,
                "confidence": confidence,
                "reason": status["reason"]
            })

    summary = {
        "total": len(predictions),
        "high_confidence": len(results["HIGH"]),
        "medium_confidence": len(results["MEDIUM"]),
        "low_confidence": len(results["LOW"]),
        "escalated_count": len(results["escalated"]),
        "escalation_rate": round(len(results["escalated"]) / max(len(predictions), 1), 3),
        "escalated_cases": results["escalated"]
    }

    print("\n[CONFIDENCE VALIDATION SUMMARY]")
    print(f"  Total scans:        {summary['total']}")
    print(f"  High confidence:    {summary['high_confidence']}")
    print(f"  Medium confidence:  {summary['medium_confidence']}")
    print(f"  Low confidence:     {summary['low_confidence']}")
    print(f"  Escalated:          {summary['escalated_count']} ({summary['escalation_rate']*100:.1f}%)")

    return summary


# ── Quick self-test ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    test_cases = [
        {"image_id": "scan_001.png", "confidence": 0.92},
        {"image_id": "scan_002.png", "confidence": 0.65},
        {"image_id": "scan_003.png", "confidence": 0.31},
        {"image_id": "scan_004.png", "confidence": 0.88},
        {"image_id": "scan_005.png", "confidence": 0.55},
    ]

    print("--- Testing individual checks ---")
    for case in test_cases:
        result = check_confidence(case["confidence"])
        print(f"  {case['image_id']}: {result['level']} — escalate={result['escalate']}")

    print("\n--- Batch validation ---")
    validate_batch(test_cases)
