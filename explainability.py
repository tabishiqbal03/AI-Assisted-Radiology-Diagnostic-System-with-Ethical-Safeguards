"""
explainability.py
-----------------
Ethical goal: Transparency / Explainability
-----------------------------------------------------------------------
Generates saliency maps showing which regions of an X-ray most influenced
the model's prediction, giving clinicians a basis to interrogate and
override AI-generated recommendations (Kundu, 2022).

Uses occlusion-based saliency instead of Grad-CAM, which avoids the
inplace ReLU conflict inside torchxrayvision's DenseNet forward pass.

Occlusion works by sliding a small black patch across the image,
re-running the model each time, and recording how much the confidence
drops — regions where occlusion causes the biggest drop are the most
influential for the prediction.
"""

import numpy as np
import torch
import os

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


def occlusion_saliency(model, image_tensor: torch.Tensor,
                       class_index: int,
                       patch_size: int = 28,
                       stride: int = 14) -> np.ndarray:
    """
    Generate a saliency map using occlusion sensitivity.

    Slides a black patch across the image in steps, re-runs the model
    at each position, and measures how much confidence drops.
    High-drop regions = most important areas for the prediction.

    Args:
        model:        torchxrayvision model (eval mode).
        image_tensor: Preprocessed tensor, shape (1, 1, 224, 224).
        class_index:  Target pathology class index.
        patch_size:   Size of the occlusion patch in pixels (default 28).
        stride:       Step size between patch positions (default 14).

    Returns:
        2D numpy heatmap, normalised to [0, 1].
    """
    _, _, H, W = image_tensor.shape

    # Baseline confidence with no occlusion
    with torch.no_grad():
        baseline_output = model(image_tensor)
        baseline_score = torch.sigmoid(baseline_output)[0, class_index].item()

    # Build an empty heatmap to accumulate sensitivity scores
    heatmap = np.zeros((H, W), dtype=np.float32)
    counts  = np.zeros((H, W), dtype=np.float32)

    positions = []
    for y in range(0, H - patch_size + 1, stride):
        for x in range(0, W - patch_size + 1, stride):
            positions.append((y, x))

    print(f"[EXPLAINABILITY] Running occlusion saliency ({len(positions)} patches)...")

    for y, x in positions:
        # Copy image and black out the patch region
        occluded = image_tensor.clone()
        occluded[0, 0, y:y+patch_size, x:x+patch_size] = -1024.0  # black in xrv scale

        with torch.no_grad():
            out = model(occluded)
            score = torch.sigmoid(out)[0, class_index].item()

        # Sensitivity = how much confidence dropped when this region was hidden
        drop = max(baseline_score - score, 0.0)

        # Accumulate into heatmap (patches overlap due to stride < patch_size)
        heatmap[y:y+patch_size, x:x+patch_size] += drop
        counts[y:y+patch_size, x:x+patch_size]  += 1.0

    # Average overlapping patch contributions
    counts = np.where(counts == 0, 1, counts)
    heatmap = heatmap / counts

    # Normalise to [0, 1]
    if heatmap.max() > 0:
        heatmap = heatmap / heatmap.max()

    return heatmap


def generate_gradcam(model, image_tensor: torch.Tensor,
                     top_pathology: str, all_predictions: dict,
                     output_path: str) -> str:
    """
    Generate and save a saliency map for the top predicted pathology.
    Named generate_gradcam for compatibility with pipeline.py.

    Args:
        model:            torchxrayvision DenseNet model.
        image_tensor:     Preprocessed image tensor.
        top_pathology:    Name of the top-predicted pathology.
        all_predictions:  Dict of {pathology_name: probability}.
        output_path:      Where to save the output image.

    Returns:
        Path to the saved saliency map image, or None on failure.
    """
    pathologies = list(model.pathologies)

    if top_pathology not in pathologies:
        print(f"[EXPLAINABILITY WARNING] '{top_pathology}' not in model pathologies. Skipping.")
        return None

    class_index = pathologies.index(top_pathology)
    confidence  = all_predictions[top_pathology]

    # Generate heatmap via occlusion
    heatmap = occlusion_saliency(model, image_tensor, class_index)

    # Recover original image for display (normalise to [0,1])
    original = image_tensor.squeeze().numpy()
    original_norm = (original - original.min()) / (original.max() - original.min() + 1e-8)

    os.makedirs(
        os.path.dirname(output_path) if os.path.dirname(output_path) else ".",
        exist_ok=True
    )

    if MATPLOTLIB_AVAILABLE:
        _save_overlay(original_norm, heatmap, top_pathology, confidence, output_path)
    else:
        np.save(output_path.replace(".png", ".npy"), heatmap)
        print("[EXPLAINABILITY] Saved as .npy (install matplotlib for image output).")

    return output_path


def _save_overlay(original: np.ndarray, heatmap: np.ndarray,
                  pathology: str, confidence: float, output_path: str):
    """Save a side-by-side panel: original X-ray | saliency overlay."""
    colormap = cm.get_cmap("jet")
    heatmap_coloured = colormap(heatmap)[:, :, :3]

    original_rgb = np.stack([original] * 3, axis=-1)
    overlay = np.clip(0.6 * original_rgb + 0.4 * heatmap_coloured, 0, 1)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    fig.suptitle(
        f"Occlusion Saliency Map\nPrediction: {pathology}  (confidence: {confidence:.3f})",
        fontsize=12
    )
    axes[0].imshow(original, cmap="gray")
    axes[0].set_title("Original X-ray")
    axes[0].axis("off")

    axes[1].imshow(overlay)
    axes[1].set_title("Saliency Overlay\n(red = high influence, blue = low)")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[EXPLAINABILITY] Saliency map saved: {output_path}")


if __name__ == "__main__":
    print("Explainability module loaded (occlusion-based saliency).")
    print("Call generate_gradcam(model, image_tensor, pathology, predictions, path) from pipeline.py")
