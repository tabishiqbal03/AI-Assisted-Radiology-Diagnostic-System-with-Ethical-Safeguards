# AI Healthcare Diagnostic System — COMP41820

Ethical implementation of an AI-assisted radiology diagnostic pipeline.  
Covers both functional goals (image classification, triage) and ethical goals
(safety, fairness, transparency, accountability, privacy).

---

## File Structure

```
pipeline.py           ← Main entry point — run this
confidence_checker.py ← Ethical goal: Patient Safety
fairness_auditor.py   ← Ethical goal: Fairness / Non-Discrimination
explainability.py     ← Ethical goal: Transparency (Grad-CAM)
audit_logger.py       ← Ethical goal: Accountability
privacy_checker.py    ← Ethical goal: Data Privacy
outputs/              ← Created automatically — logs + saliency maps go here
```

---

## Setup

```bash
pip install torch torchvision torchxrayvision numpy pillow matplotlib scikit-learn pydicom
```

> Note: `pydicom` is only required if you are processing real `.dcm` (DICOM) files.  
> For `.png` / `.jpg` images it is not needed.

---

## Running the tests (no X-ray image needed)

Each module has a self-test at the bottom. Run them independently to generate
the screenshots needed for section 3.3:

```bash
# Test 1: Confidence checker — shows escalation logic
python confidence_checker.py

# Test 2: Fairness auditor — shows subgroup audit + alerts
python fairness_auditor.py

# Test 3: Audit logger — shows log entries + summary
python audit_logger.py

# Test 4: Privacy checker — shows pass/fail for clean vs dirty metadata
python privacy_checker.py
```

---

## Running the full pipeline

Place a chest X-ray image (`.png` or `.jpg`) in the project folder, then:

```bash
python pipeline.py
```

By default it looks for `sample_xray.png`. Edit the `SAMPLE_IMAGE` path at
the bottom of `pipeline.py` to use a different file.

### Getting a sample X-ray image

Download one chest X-ray from the NIH ChestX-ray14 dataset:
https://nihcc.app.box.com/v/ChestXray-NIHCC

Or use any chest X-ray `.png` you have — the model will process it.

---

## What each script does

| Script | Ethical Goal | What it validates |
|--------|-------------|-------------------|
| `confidence_checker.py` | Patient Safety | Blocks low-confidence outputs from reaching clinicians |
| `fairness_auditor.py` | Fairness | Detects AUC/FNR gaps across age and sex subgroups |
| `explainability.py` | Transparency | Generates Grad-CAM heatmap overlaid on X-ray |
| `audit_logger.py` | Accountability | Writes every prediction to a traceable JSON log |
| `privacy_checker.py` | Data Privacy | Blocks images with unstripped patient identifiers |

---

## Evidence screenshots (for section 3.3)

Run each module's self-test and screenshot the terminal output. For the
full pipeline, screenshot:
1. The terminal output showing prediction + confidence + alerts
2. The `outputs/` folder showing the saved Grad-CAM `.png`
3. The `outputs/audit_log.json` file contents
