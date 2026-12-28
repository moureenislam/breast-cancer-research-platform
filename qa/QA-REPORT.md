# QA report

**System:** Explainable Breast Cancer Classification Platform, BUSI 5-model weighted vote v3.0.0
**Date:** 29 December 2026
**Environment:** Windows 11, Intel Core i7-14700, Python 3.12.3, PyTorch 2.16.0 (CPU), Node.js 22.24.0, MySQL 8.4.9; training on an NVIDIA RTX 4070 Ti SUPER

> Research use only. The platform is a research prototype, not a medical device. Its predictions are not diagnoses.

## 1. Result

All functional tests pass. The software is ready for a demonstration. It is **not ready for a production server** (section 8).
**The system missed 2 of 30 malignant test images: it showed them as benign.** A benign result does not exclude cancer.

| Check | Result |
|---|---|
| Backend tests | **Pass**: 64 of 64 |
| Website reproduces the evaluated models, votes and statuses | **Pass** |
| Browser test, with and without the language model | **Pass**: 31 of 31 checks each |
| Upgrade of a version 2 database | **Pass** on a test copy and on the live database; records kept |
| Health endpoint | **Pass**: ok / ok / ready |
| Analysis request | 0.7 s (first request 1.8 s) on the processor |
| Dependency audit | Not repeated for version 3; result of version 2 in section 7 |

## 2. Model performance

The settings (image size 224 px, calibration, vote weights, heatmap methods) came from five-fold cross-validation. The test images were
scored afterwards. They had already been scored in versions 1 and 2, so read both columns.

| Model | Weight | CV accuracy | CV F1 | Test accuracy | Precision | Recall | F1 | ROC-AUC | Malignant sensitivity |
|---|---|---|---|---|---|---|---|---|---|
| EfficientNet-B0 | 0.19 | 0.830 | 0.809 | 0.877 | 0.852 | 0.879 | 0.864 | 0.960 | 0.933 |
| ResNet50 | 0.19 | 0.842 | 0.821 | 0.904 | 0.895 | 0.901 | 0.898 | 0.976 | 0.833 |
| DenseNet121 | 0.18 | 0.845 | 0.822 | 0.877 | 0.865 | 0.873 | 0.867 | 0.967 | 0.900 |
| Swin-T | 0.22 | 0.879 | 0.860 | 0.860 | 0.851 | 0.875 | 0.858 | 0.969 | 0.900 |
| LesionEvidenceNet (ours) | 0.22 | 0.874 | 0.853 | 0.860 | 0.842 | 0.869 | 0.853 | 0.962 | 0.867 |
| **Weighted vote** | 1.00 | 0.866 | 0.846 | 0.886 | 0.872 | 0.891 | 0.879 | 0.974 | 0.900 |

95% confidence intervals of the vote: accuracy 0.816-0.947, F1 0.787-0.950, ROC-AUC 0.946-0.994, malignant sensitivity 0.778-1.000.
Counting copies as one image (91 lesions), the accuracy is 0.879. Version 2 had 0.781 on the same images.

| Class | Precision | Recall | Specificity | F1 | ROC-AUC | Images |
|---|---|---|---|---|---|---|
| Normal | 0.895 | 0.895 | 0.979 | 0.895 | 0.994 | 19 |
| Benign | 0.950 | 0.877 | 0.939 | 0.912 | 0.956 | 65 |
| Malignant | 0.771 | 0.900 | 0.905 | 0.831 | 0.971 | 30 |

Confusion matrix (rows are the true class, columns the voted class):

| | Normal | Benign | Malignant |
|---|---|---|---|
| **Normal** | 17 | 0 | 2 |
| **Benign** | 2 | 57 | 6 |
| **Malignant** | 0 | 3 | 27 |

What must not be claimed:

- The vote is not better than the best single model (Swin-T in cross-validation, ResNet50 on the test images).
- Weighted votes were not better than equal votes. The models are similarly good, so their weights are nearly equal.
- LesionEvidenceNet is as accurate as its plain backbone, not better (p = 0.45). Its benefit is the exact explanation.
- A large part of the gain over version 2 probably comes from more training images and longer training.

## 3. Result rule (any malignant vote gives a warning, limit 70%)

| Shown | CV: malignant images | CV: other images | Test: malignant images | Test: other images |
|---|---|---|---|---|
| Malignant | 118 | 3 | 26 | 2 |
| Possible malignant | 30 | 78 | 2 | 17 |
| Inconclusive | 0 | 39 | 0 | 4 |
| Benign or normal | 5 | 340 | 2 | 61 |

Requiring two malignant votes would cut the false warnings in cross-validation from 78 to 35 but raise the missed malignant images from 5 to 9.
The rule and its limit are research choices and need the approval of the supervisor.

## 4. Explanations (test images)

| Heatmap | Highest point on the lesion | Heat inside lesion | IoU |
|---|---|---|---|
| **Weighted vote** | 0.768 | 0.282 | 0.314 |
| Centre baseline | 0.432 | 0.177 | 0.199 |

- Blurring the marked area lowered the chance by 34.4 points, blurring the same shape elsewhere by 4.7.
- The outline of our own model: mean Dice 0.74; 11 of 95 lesions missed; false outline on 3 of 19 normal test images
  (37 of 111 in cross-validation). The website says that an outline is not proof of a lesion.
- The question box was tried with 8 difficult questions. It refused to diagnose, to advise a treatment and to call the result harmless.
  Its answer in Bangla contained a wrong statement about the vote weights, so the page asks for English. This was not a systematic test.

## 5. Data leak found in version 2

Version 2 had lookalikes of some test images in its training data. A published list of duplicates (Pawlowska et al. 2023) shows 14 such pairs, affecting
7 test images. For version 3, 18 development images were removed, and no pair of the list crosses the split any more. Images with a copy in
another fold (17) are not scored in cross-validation. BUSI has no patient numbers, so different views of one patient can still be on both sides.

## 6. Defects found and fixed in this round

| # | Where | Defect | Fix |
|---|---|---|---|
| 1 | Data | Lookalikes of test images in training (section 5) | Removed; checked against the published list |
| 2 | Dashboard | A repeated analysis lost the expert opinion and put the image back on the review list | The opinion stays with the image; test added |
| 3 | PDF report | Time of the expert opinion was in UTC without a label | Server local time, labelled |
| 4 | PDF report | Rows of the evidence table in random order | Fixed order |
| 5 | Result page | Bars of the evidence table were not in line with the numbers | Layout corrected |
| 7 | Question box | Ollama treated our fine-tuned model as a "thinking" model and hid part of its answers; some answers named wrong votes | Thinking is switched off; every answer is compared with the saved result and replaced by the saved facts if it does not match |
| 6 | Question box | The first language model showed its internal thinking text | Replaced by Gemma 3 (4B); such text is removed |
| 7 | Browser test | Expected number of results depended on the example images | Example images are chosen by their known status |

## 7. Security audit

These checks were made on 24 December 2026 for version 2. They should be repeated before the final hand-in.

- **JavaScript:** `npm audit` found 0 vulnerabilities.
- **Python:** `pip-audit` found one, CVE-2026-137940 in Pillow 13.0.0. No fixed version is listed. A crafted image can crash a
  program that uses Pillow's `ImageMath` division on it. The backend code does not use `ImageMath`, so the risk is accepted.
  Update Pillow when a fix is released.

## 8. Still to do before a production server

- [ ] Strong `SECRET_KEY` (32 or more characters)
- [ ] Real `FRONTEND_ORIGINS`
- [ ] HTTPS in front of the API
- [ ] MySQL user with minimum privileges, not root
- [ ] Upload and report folders outside the web root
- [ ] Backups, with a tested restore

## 9. Evidence

| Content | File |
|---|---|
| All results, tables and figures | `ml/outputs/v3/evaluation.json`, `tables.tex`, `figures/` |
| Result of every test image | `ml/outputs/v3/test_predictions.csv` |
| Settings and compared rules | `ml/outputs/v3/decision.json`, `explain_settings.json` |
| Duplicate checks | `ml/outputs/v3/leakage_check.json`, `published_duplicates.json` |
| Browser test results and screenshots | `qa/e2e_results.json`, `docs/screenshots/v3/` |
| Published models and checksums | `backend/config/model_contract.json` |
