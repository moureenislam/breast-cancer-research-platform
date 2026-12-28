"""Duplicate BUSI pictures published by Pawlowska et al. (2023), used as a third check besides our two own checks.

  crossing(images, folds)  pictures whose copy lies in another fold (not scored in cross-validation)
  groups(images)           a group number per picture; copies of one picture share it (used for confidence intervals)

`python duplicates.py` writes outputs/v3/published_duplicates.json: how the list relates to our split.
"""
from __future__ import annotations

import json

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from common import ROOT, read_manifest

LIST = json.loads((ROOT / "busi_published_duplicates.json").read_text(encoding="utf-8"))
base = lambda image: str(image).rsplit("/", 1)[-1]


def links(images) -> np.ndarray:
    index = {base(n): i for i, n in enumerate(images)}
    return np.array([(index[a], index[b]) for a, b in LIST["same_lesion_pairs"] if a in index and b in index], int).reshape(-1, 2)


def groups(images) -> np.ndarray:
    pairs, n = links(images), len(images)
    return connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), (n, n)), directed=False)[1]


def crossing(images, folds: np.ndarray) -> np.ndarray:
    bad = np.zeros(len(images), bool)
    pairs = links(images)
    bad[pairs[folds[pairs[:, 0]] != folds[pairs[:, 1]]].ravel()] = True
    return bad


def main() -> None:
    from train_v3 import OUT, development_rows, fold_ids

    split = {base(r["image"]): r["split"] for r in read_manifest()}
    kept = development_rows()
    names = [r["image"] for r in kept]
    remaining = {base(n) for n in names}
    across = [p for p in LIST["same_lesion_pairs"] if all(x in split for x in p) and (split[p[0]] == "test") != (split[p[1]] == "test")]
    test = [n for n, s in split.items() if s == "test"]
    result = {"source": LIST["source"], "published_pairs": len(LIST["same_lesion_pairs"]), "pairs_across_test_and_development_in_v2": len(across),
              "test_images_affected_in_v2": sorted({x for p in across for x in p if split[x] == "test"}),
              "pairs_across_test_and_development_in_v3": sum(any(x in remaining for x in p) for p in across),
              "development_images_not_scored_in_cross_validation": int(crossing(names, fold_ids(kept)).sum()),
              "test_images": len(test), "different_lesions_in_test": int(len(set(groups(test)))), "axilla_images_in_test": sum(n in set(LIST["axilla_images"]) for n in test)}
    (OUT / "published_duplicates.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
