# How to read the result

## What the five results mean
Malignant: the weighted vote is malignant and its chance is at least 70%. Inconclusive – possible malignant: at least one model says malignant, but the result is not strong enough to call it malignant. Inconclusive: no model says malignant, but the models disagree too much or the chance is below 70%. Benign or Normal: no model says malignant, and the winning class has more than half of the vote and a chance of at least 70%.

## Why is the result inconclusive?
There are two possible reasons. The chance of the winning class is below the limit of 70%, or no class has more than half of the vote. Inconclusive means that the AI cannot answer. It does not mean that the image is harmless. An expert should review the image.

## Why possible malignant when most models say benign?
A missed cancer is worse than a false alarm. If even one model says malignant, the website never shows a plain benign or normal result. It shows "Inconclusive – possible malignant" and asks for an expert review. Many of these cases turn out to be benign, so this result is a warning, not a finding.

## Difference between vote weight and chance
The vote weight says how much of the vote the agreeing models hold. Better models have more weight. The chance is the weighted average of the chances from all models. A class can hold 80% of the vote and still have a lower chance, because the vote counts only the first choice of each model.

## Is the prediction right? Can the AI be wrong?
Nobody can know that from the AI alone. The AI makes mistakes in both directions: it can miss a cancer and it can raise a false alarm. Signs of a less reliable result: the models disagree, the chance is near the limit, a warning says that the image looks unfamiliar, or the blur test shows that the highlighted area did not matter. Only an examination by a doctor, and a biopsy if needed, can give the answer.

## What should be done next?
The website does not give medical advice. Malignant, possible malignant and inconclusive results should be reviewed by an expert. The expert can record an opinion on the result page; it is saved next to the AI result and does not change it. Questions about treatment or further tests belong to a doctor.

## Comparing an earlier scan with a new one
The comparison page shows two analyses of the same patient side by side: the result, the chances and the lesion outline. It cannot prove that a lesion grew or shrank, because the pictures have no scale, and zoom, angle and position can differ. Both scans should show the same side and should be analysed with the same version of the AI.
