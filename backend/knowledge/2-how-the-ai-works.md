# How the AI works

## Which models are used?
Five models look at the same image: EfficientNet-B0, ResNet50 and DenseNet121 (convolutional networks), Swin-T (a transformer) and LesionEvidenceNet (our own model). Each one gives a chance for normal, benign and malignant. All were first trained on ordinary photographs (ImageNet) and then on breast ultrasound images.

## How is the vote weighted?
Each model votes for its most likely class. A model that did better on images it had not been trained on gets more weight. The weights were set by cross-validation, never with the test images. The class with the largest total weight wins the vote.

## What is LesionEvidenceNet, our own model?
It finds and outlines the lesion first. Its score for each class is then a plain sum of parts: the whole image, how clearly a lesion was found, the inside of the lesion, the tissue around the lesion, and a fixed starting point. Because it is a sum, the result page can show exactly how much each part added. The parts show how the model calculated its score. They do not prove a medical cause.

## What does the heatmap show?
The heatmap (Grad-CAM or Grad-CAM++) marks the areas that influenced the result most in red and yellow. Blue areas had the least influence. It shows where the models were sensitive. It does not prove that a lesion is there, and it does not name a clinical sign.

## What is the blur test?
The website blurs only the highlighted area and asks the models again. If the chance drops clearly, the models relied on that area. If it hardly changes, the heatmap should be read with caution. If the chance rises, the details in that area spoke against the result.

## What are the reference images?
They are labelled images from the training data. The website shows the ones that look most similar to the uploaded image for each class, so that a person can compare them by eye. Similar pictures can still have a different diagnosis.

## What does the "unfamiliar image" warning mean?
The image does not look like the breast ultrasound images that the models learned from. It may be another body part, another type of scan or a very different machine. The result may then be meaningless.
