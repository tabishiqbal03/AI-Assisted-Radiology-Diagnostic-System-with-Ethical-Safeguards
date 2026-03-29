"""
pipeline.py
-----------
Main diagnostic pipeline for the AI-assisted radiology system.
Loads chest X-ray images, runs them through a pre-trained DenseNet model,
and produces predictions + confidence scores.

Requires:
    pip install torchxrayvision torch torchvision numpy pillow pydicom
"""

import os
import json
import numpy as np
from PIL import Image
import torch
import torchxrayvision as xrv
import torchvision.transforms as transforms

from confidence_checker import check_confidence
from fairness_auditor import FairnessAuditor
from explainability import generate_gradcam
from audit_logger import AuditLogger
from privacy_checker import check_privacy

# ── Model setup ────────────────────────────────────────────────────────────────

def load_model():
    """Load a pre-trained DenseNet-121 model from torchxrayvision."""
    model = xrv.models.DenseNet(weights="densenet121-res224-all")
    model.eval()
    return model


def preprocess_image(image_path: str) -> torch.Tensor:
    """
    Load and preprocess a chest X-ray image for the model.
    torchxrayvision expects images normalised to [-1024, 1024].
    """
    img = Image.open(image_path).convert("L")          # grayscale
    img = img.resize((224, 224))
    img_array = np.array(img, dtype=np.float32)

    # Normalise to [-1024, 1024] as required by torchxrayvision
    img_array = (img_array / 255.0) * 2048 - 1024

    # Shape: (1, 1, 224, 224) — batch × channel × H × W
    tensor = torch.from_numpy(img_array).unsqueeze(0).unsqueeze(0)
    return tensor


# ── Core prediction ─────────────────────────────────────────────────────────

def predict(model, image_tensor: torch.Tensor) -> dict:
    """
    Run the model on a preprocessed image tensor.
    Returns a dict of {pathology_name: probability}.
    """
    with torch.no_grad():
        output = model(image_tensor)                   # shape: (1, num_classes)

    probs = torch.sigmoid(output).squeeze().numpy()    # convert logits → probabilities
    pathologies = model.pathologies                    # list of condition names

    return {pathology: float(prob) for pathology, prob in zip(pathologies, probs)}


# ── Full pipeline ────────────────────────────────────────────────────────────

def run_pipeline(image_path: str, patient_metadata: dict = None, output_dir: str = "outputs"):
    """
    Full pipeline for a single chest X-ray image.

    Args:
        image_path:        Path to the X-ray image file (.png / .jpg / .dcm)
        patient_metadata:  Optional dict with keys like 'age', 'sex', 'patient_id'
                           (used for fairness auditing and privacy checking)
        output_dir:        Directory where outputs (logs, saliency maps) are saved

    Returns:
        result dict with prediction, confidence status, and audit info
    """
    os.makedirs(output_dir, exist_ok=True)
    logger = AuditLogger(log_path=os.path.join(output_dir, "audit_log.json"))

    # ── Step 1: Privacy check ───────────────────────────────────────────────
    # Ensure no patient identifiers leak into the pipeline
    privacy_ok, privacy_issues = check_privacy(image_path, patient_metadata)
    if not privacy_ok:
        print(f"[PRIVACY ALERT] Identifiable metadata found: {privacy_issues}")
        print("  → Image will not be processed until metadata is stripped.")
        logger.log_event(
            image_id=os.path.basename(image_path),
            prediction=None,
            confidence=None,
            escalated=True,
            fairness_alert=False,
            saliency_map_path=None,
            notes=f"Blocked by privacy checker: {privacy_issues}"
        )
        return {"status": "blocked", "reason": privacy_issues}

    # ── Step 2: Load model and run prediction ──────────────────────────────
    model = load_model()
    image_tensor = preprocess_image(image_path)
    predictions = predict(model, image_tensor)

    # Top prediction = highest probability pathology
    top_pathology = max(predictions, key=predictions.get)
    top_confidence = predictions[top_pathology]

    print(f"\n[PREDICTION] {top_pathology}: {top_confidence:.3f} confidence")

    # ── Step 3: Confidence threshold check ────────────────────────────────
    # Ethical goal: do not issue uncertain diagnoses without human review
    confidence_status = check_confidence(top_confidence)
    if confidence_status["escalate"]:
        print(f"[CONFIDENCE ALERT] Low confidence ({top_confidence:.3f}) — escalating to human review.")

    # ── Step 4: Explainability — generate Grad-CAM saliency map ───────────
    # Ethical goal: transparency — clinicians must be able to see what the model attended to
    saliency_path = os.path.join(output_dir, f"{os.path.basename(image_path)}_gradcam.png")
    generate_gradcam(model, image_tensor, top_pathology, predictions, saliency_path)
    print(f"[EXPLAINABILITY] Saliency map saved to: {saliency_path}")

    # ── Step 5: Fairness check ─────────────────────────────────────────────
    # Ethical goal: flag if this patient belongs to a group with known performance gaps
    fairness_alert = False
    if patient_metadata:
        auditor = FairnessAuditor()
        fairness_alert, fairness_detail = auditor.check_single_case(
            prediction=top_confidence,
            metadata=patient_metadata
        )
        if fairness_alert:
            print(f"[FAIRNESS ALERT] {fairness_detail}")

    # ── Step 6: Audit log ─────────────────────────────────────────────────
    # Ethical goal: accountability — every prediction is recorded with full context
    logger.log_event(
        image_id=os.path.basename(image_path),
        prediction=top_pathology,
        confidence=top_confidence,
        escalated=confidence_status["escalate"],
        fairness_alert=fairness_alert,
        saliency_map_path=saliency_path,
        notes=confidence_status.get("reason", "")
    )

    result = {
        "status": "processed",
        "image": os.path.basename(image_path),
        "top_prediction": top_pathology,
        "confidence": round(top_confidence, 4),
        "all_predictions": {k: round(v, 4) for k, v in predictions.items()},
        "escalated_for_review": confidence_status["escalate"],
        "fairness_alert": fairness_alert,
        "saliency_map": saliency_path,
    }

    print("\n[RESULT SUMMARY]")
    print(json.dumps(result, indent=2))
    return result


# ── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Example usage — swap in a real image path to test
    # Download a sample from: https://nihcc.app.box.com/v/ChestXray-NIHCC
    SAMPLE_IMAGE = "sample_xray.png"
    SAMPLE_METADATA = {
        "patient_id": "ANONYMISED_001",   # already anonymised — no real ID
        "age": 45,
        "sex": "M"
    }

    if not os.path.exists(SAMPLE_IMAGE):
        print(f"Place a chest X-ray image at '{SAMPLE_IMAGE}' to test the pipeline.")
    else:
        run_pipeline(SAMPLE_IMAGE, SAMPLE_METADATA)
