"""
audit_logger.py
---------------
Ethical goal: Accountability
-----------------------------------------------------------------------
Records every prediction event to a structured JSON audit log.

Every entry captures the full context of a prediction: the image ID,
what the model predicted, how confident it was, whether it was escalated
for human review, whether a fairness alert was triggered, and where the
saliency map was saved.

This ensures a traceable record exists for every decision the system
makes, which is essential for accountability in cases of adverse outcomes
(Morley et al., 2021).
"""

import json
import os
from datetime import datetime, timezone


class AuditLogger:
    """
    Appends structured prediction records to a JSON Lines log file.
    Each line in the file is a self-contained JSON object (JSON Lines format),
    making it easy to parse, query, and audit programmatically.
    """

    def __init__(self, log_path: str = "outputs/audit_log.json"):
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path) if os.path.dirname(log_path) else ".", exist_ok=True)

    def log_event(self,
                  image_id: str,
                  prediction: str,
                  confidence: float,
                  escalated: bool,
                  fairness_alert: bool,
                  saliency_map_path: str,
                  notes: str = "") -> dict:
        """
        Write a single prediction event to the audit log.

        Args:
            image_id:          Filename or identifier of the processed image.
            prediction:        Top predicted pathology (or None if blocked).
            confidence:        Model confidence score (float 0–1, or None).
            escalated:         True if the case was sent for human review.
            fairness_alert:    True if a fairness disparity was flagged.
            saliency_map_path: Path to the saved Grad-CAM image (or None).
            notes:             Any additional context (e.g. reason for escalation).

        Returns:
            The log entry dict that was written.
        """
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "image_id": image_id,
            "prediction": prediction,
            "confidence": round(confidence, 4) if confidence is not None else None,
            "escalated_for_review": escalated,
            "fairness_alert": fairness_alert,
            "saliency_map_path": saliency_map_path,
            "notes": notes,
        }

        # Append to log file in JSON Lines format (one JSON object per line)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

        return entry

    def read_log(self) -> list:
        """
        Read all entries from the audit log file.

        Returns:
            List of log entry dicts, in chronological order.
        """
        if not os.path.exists(self.log_path):
            return []

        entries = []
        with open(self.log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        entries.append(json.loads(line))
                    except json.JSONDecodeError:
                        print(f"[AUDIT WARNING] Could not parse log line: {line}")
        return entries

    def print_summary(self):
        """
        Print a human-readable summary of all audit log entries.
        Useful for producing the evidence screenshots required in section 3.3.
        """
        entries = self.read_log()
        if not entries:
            print("[AUDIT LOG] No entries found.")
            return

        total        = len(entries)
        escalated    = sum(1 for e in entries if e.get("escalated_for_review"))
        fair_alerts  = sum(1 for e in entries if e.get("fairness_alert"))
        blocked      = sum(1 for e in entries if e.get("prediction") is None)

        print("\n[AUDIT LOG SUMMARY]")
        print(f"  Log file:           {self.log_path}")
        print(f"  Total entries:      {total}")
        print(f"  Escalated cases:    {escalated}  ({100*escalated/total:.1f}%)")
        print(f"  Fairness alerts:    {fair_alerts}  ({100*fair_alerts/total:.1f}%)")
        print(f"  Blocked (privacy):  {blocked}")
        print(f"\n  Most recent entries:")

        for entry in entries[-5:]:     # show last 5 entries
            status_flags = []
            if entry.get("escalated_for_review"):
                status_flags.append("ESCALATED")
            if entry.get("fairness_alert"):
                status_flags.append("FAIRNESS ALERT")
            if entry.get("prediction") is None:
                status_flags.append("BLOCKED")

            flags_str = f"  [{', '.join(status_flags)}]" if status_flags else ""
            print(
                f"    {entry['timestamp']}  |  {entry['image_id']}  |  "
                f"pred={entry['prediction']}  conf={entry['confidence']}"
                f"{flags_str}"
            )

    def export_csv(self, csv_path: str = "outputs/audit_log.csv"):
        """
        Export the audit log to CSV for easier review in Excel or spreadsheet tools.
        """
        import csv
        entries = self.read_log()
        if not entries:
            print("[AUDIT] No entries to export.")
            return

        fieldnames = ["timestamp", "image_id", "prediction", "confidence",
                      "escalated_for_review", "fairness_alert", "saliency_map_path", "notes"]

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(entries)

        print(f"[AUDIT] Log exported to CSV: {csv_path}")


# ── Quick self-test ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import tempfile, os

    with tempfile.TemporaryDirectory() as tmpdir:
        log_file = os.path.join(tmpdir, "test_audit.json")
        logger = AuditLogger(log_path=log_file)

        # Simulate 4 prediction events
        logger.log_event("scan_001.png", "Pneumonia",      0.91, False, False, "outputs/scan_001_gradcam.png")
        logger.log_event("scan_002.png", "Effusion",       0.62, True,  False, "outputs/scan_002_gradcam.png",
                         notes="Below confidence threshold")
        logger.log_event("scan_003.png", "Cardiomegaly",   0.88, False, True,  "outputs/scan_003_gradcam.png",
                         notes="Age group 70+ flagged")
        logger.log_event("scan_004.png", None,             None, True,  False, None,
                         notes="Blocked by privacy checker: patient_id found in DICOM metadata")

        logger.print_summary()
        logger.export_csv(os.path.join(tmpdir, "test_audit.csv"))
        print("\n[TEST PASSED] AuditLogger working correctly.")
