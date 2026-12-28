# Model pipeline (training, evaluation, explanations)

This folder produces the five models that the website uses. Every number in the app, the PDF reports, the thesis and the
paper comes from files that these scripts write to `ml/outputs/v3/`.

## Dataset

Breast Ultrasound Images Dataset (BUSI), from Kaggle (`aryashah2k/breast-ultrasound-images-dataset`). Cite:
W. Al-Dhabyani, M. Gomaa, H. Khaled, A. Fahmy, "Dataset of breast ultrasound images", *Data in Brief* 28 (2020) 104863,
doi:10.1016/j.dib.2019.104863.

Extract `archive.zip` so the folders sit at `ml/data/raw/Dataset_BUSI_with_GT/{benign,malignant,normal}/`.
Do not share the images without checking the dataset terms.

## Steps

Training needs an NVIDIA graphics card (about 12 GB of memory). The last two steps run on the processor with the website's Python environment.

| Step | Command | Output |
|---|---|---|
| 1. Group copies, make the fixed split | `python prepare_data.py` | `outputs/data/manifest.csv` |
| 2. Search for lookalikes across the split | `python check_leakage.py` | `leakage_check.json` |
| 3. Check against the published list of copies | `python duplicates.py` | `published_duplicates.json` |
| 4. Cross-validate each model at 224 and 320 pixels | `python train_v3.py cv --arch swin_t --size 320` | `cv/*.npz` |
| 5. Choose size, calibration and vote weights | `python decide_v3.py` | `decision.json` |
| 6. Choose heatmap methods and the limit for unfamiliar images | `python xai_v3.py` | `explain_settings.json` |
| 7. Train the final models on all development images | `python train_v3.py final --arch swin_t --size 320` | `models/*.pt` |
| 8. Score the test images | `python evaluate_v3.py` | `evaluation.json`, `test_predictions.csv`, `figures/`, `reference/` |
| 9. Publish to the website | `python export_model.py` | `backend/model/`, `backend/reference/`, `backend/config/model_contract.json` |
| 10. Insert the numbers in the thesis and the paper | `python report_numbers.py` | `docs/*/numbers.tex`, `docs/*/tables/` |

Models: `efficientnet_b0`, `resnet50`, `densenet121`, `swin_t`, `lesionnet`. `convnext_tiny` is the plain backbone of
LesionEvidenceNet and is trained only for comparison (step 4).

The language model of the question box is trained separately, see [llm/README.md](llm/README.md).

## Method in brief

* **Copies.** BUSI contains many copies of the same picture. Copies stay on one side of the split, copies with different labels
  are excluded, and 18 development images that looked like a test image were removed. After this, no pair of the list
  published by Pawlowska et al. (2023) crosses the split.
* **Decisions.** Image size, calibration, vote weights, heatmap methods and the limit for unfamiliar images come from
  five-fold cross-validation on 630 development images. 17 images with a copy in another fold are not scored.
* **LesionEvidenceNet** (`lesionnet.py`). A ConvNeXt-Tiny backbone and a decoder that draws the lesion. The class score is an exact
  sum of five parts: starting point, whole image, lesion found, inside the lesion, ring around it.
* **Test set.** 114 images. They were already scored for versions 1 and 2 of this project, so read them together with the
  cross-validation results.

The scripts `train.py`, `evaluate.py`, `xai_select.py`, `xai_eval.py` and `ensemble.py` belong to version 2. Version 3 still uses parts of them.
