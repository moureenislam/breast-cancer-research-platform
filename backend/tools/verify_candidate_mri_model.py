"""Isolated reproducibility check for the upstream MRI candidate.

This script does not import or call the FastAPI application and does not save
predictions. Run it against a checkout of the pinned upstream repository with
that repository's TensorFlow, NumPy, nibabel, scipy, scikit-image, and matplotlib
dependencies installed.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path


EXPECTED_COMMIT = "1bbbcb289e2a01cbd032f90fd3788e761d146ed5"
EXPECTED_CHECKPOINT_SHA256 = "85475a295bc4e8fda9deADF51BEED33E8741A00A6757334C8B12AADDCE627E90".lower()
EXPECTED_WEIGHT_COUNT = 80

# Same 11-element example vector passed by upstream Make_Prediction_on_MRI.py.
# It is a code-path test value, not a claim that these are valid patient data.
DEMO_CLINICAL_INPUT = [0.0, 0.51, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("repository", type=Path, help="Path to an upstream repository checkout")
    args = parser.parse_args()
    root = args.repository.resolve()
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise SystemExit("A Git checkout is required to verify the pinned upstream revision") from exc
    if commit != EXPECTED_COMMIT:
        raise SystemExit(f"Expected upstream commit {EXPECTED_COMMIT}, found {commit}")

    code_dir = root / "code"
    weights_path = root / "model" / "pretrained_model_weights.npy"
    sample_dir = root / "data" / "Breast_MRI_001"
    channel_paths = [
        sample_dir / "T1_axial_02.nii.gz",
        sample_dir / "T1_axial_slope1.nii.gz",
        sample_dir / "T1_axial_slope2.nii.gz",
    ]

    for required in [code_dir / "utils.py", weights_path, *channel_paths]:
        if not required.is_file():
            raise SystemExit(f"Required upstream file is missing: {required}")

    try:
        import numpy as np
        import tensorflow as tf
    except ImportError as exc:
        raise SystemExit(f"Verification dependencies unavailable: {exc}") from exc

    digest = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    print(f"checkpoint={weights_path}")
    print(f"checkpoint_bytes={weights_path.stat().st_size}")
    print(f"checkpoint_sha256={digest}")
    if digest != EXPECTED_CHECKPOINT_SHA256:
        raise SystemExit("Checkpoint hash does not match the audited upstream artifact")

    sys.path.insert(0, str(code_dir))
    from utils import UNet_v0_2D_Classifier, generate_gradCAM_image, load_and_preprocess

    model = UNet_v0_2D_Classifier(
        input_shape=(512, 512, 3),
        pool_size=(2, 2),
        deconvolution=True,
        depth=6,
        n_base_filters=42,
        activation_name="softmax",
        L2=1e-5,
        USE_CLINICAL=True,
    )
    weights = np.load(weights_path, allow_pickle=True, encoding="latin1")
    print(f"weight_array_count={len(weights)}")
    if len(weights) != EXPECTED_WEIGHT_COUNT:
        raise SystemExit("Checkpoint tensor count differs from the audited artifact")
    model.set_weights(weights)
    print(f"tensorflow={tf.__version__}")
    print(f"model_input_shapes={model.input_shape}")
    print(f"model_output_shape={model.output_shape}")

    # Upstream sample files are already preprocessed three-channel NIfTI files.
    # The official demo passes an empty precontrast path and supplies a clinical
    # vector for every section; this mirrors that path without persisting output.
    volume, original_shape = load_and_preprocess(
        [str(path) for path in channel_paths],
        T1_pre_nii_path="",
        imaging_protocol="axial",
        side="",
        debug=False,
    )
    if volume is None or volume.ndim != 4 or tuple(volume.shape[1:]) != (512, 512, 3):
        raise SystemExit(f"Unexpected preprocessed sample shape: {None if volume is None else volume.shape}")

    clinical = np.tile(np.asarray(DEMO_CLINICAL_INPUT, dtype=np.float32), (volume.shape[0], 1))
    probabilities = model.predict([volume, clinical], batch_size=1, verbose=0)
    if probabilities.shape != (volume.shape[0], 2):
        raise SystemExit(f"Unexpected output shape: {probabilities.shape}")
    if not np.isfinite(probabilities).all():
        raise SystemExit("Model emitted non-finite values")
    malignant_scores = probabilities[:, 1]
    max_index = int(np.argmax(malignant_scores))
    print(f"preprocessed_shape={volume.shape}")
    print(f"original_shape={original_shape}")
    print(f"output_shape={probabilities.shape}")
    print(f"class1_scores_finite_and_softmax={bool(np.allclose(probabilities.sum(axis=1), 1, atol=1e-5))}")
    print(f"breast_score_max={float(malignant_scores[max_index]):.8f}")
    print(f"max_score_section={max_index}")

    heatmap, _image, overlay = generate_gradCAM_image(
        model,
        volume[max_index : max_index + 1],
        np.asarray(DEMO_CLINICAL_INPUT, dtype=np.float32)[None, :],
        alpha=0.30,
    )
    print(f"gradcam_method=upstream make_gradCAM_heatmap; target=second-last layer whose name starts with activation")
    print("gradcam_class_index=1")
    print(f"gradcam_map_shape={np.asarray(heatmap).shape}")
    print(f"gradcam_overlay_size={overlay.size}")
    print("NOTE: The example clinical vector and public sample only verify execution, not clinical performance.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
