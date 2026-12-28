"""Step 3b - choose the explanation method (Grad-CAM or Grad-CAM++) on the VALIDATION split.

The test split must not drive any decision, so the method is fixed here, before xai_eval.py
scores both methods on the test split. Rule: highest pointing-game score, ties broken by
energy inside the lesion. export_model.py publishes the method chosen here.

Run after evaluate.py (which selects the classifier) and before xai_eval.py.
Writes outputs/xai/xai_method_selection.json
"""
from __future__ import annotations

import json

import torch

from common import CLASSES, IMAGE_SIZE, ROOT, TARGET_LAYERS, build_model, eval_transform, load_image, load_mask, read_manifest
from gradcam import GradCAM
from xai_eval import METHODS, OUT, localisation, summarise


def main() -> None:
    selected = json.loads((ROOT / "outputs" / "eval" / "metrics.json").read_text(encoding="utf-8"))["selected_model"]
    model = build_model(selected, pretrained=False)
    model.load_state_dict(torch.load(ROOT / "outputs" / "models" / f"{selected}.pt", map_location="cpu"))
    model.eval()
    cammer = GradCAM(model, TARGET_LAYERS[selected])
    scores = {m: [] for m in METHODS}
    for row in read_manifest("val"):
        mask = load_mask(row, (IMAGE_SIZE, IMAGE_SIZE))
        if not mask.any():
            continue
        x = eval_transform(load_image(ROOT / row["image"]))[None]
        for m in METHODS:
            scores[m].append(localisation(cammer(x, method=m)[0], mask))
    summary = {m: summarise(v) for m, v in scores.items()}
    chosen = max(METHODS, key=lambda m: (summary[m]["pointing_game"], summary[m]["energy_inside"]))
    result = {"split": "val", "model": selected, "rule": "highest pointing game, then energy inside the lesion",
              "classes": CLASSES, "scores": summary, "selected_method": chosen}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "xai_method_selection.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
