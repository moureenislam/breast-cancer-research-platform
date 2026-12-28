# How accurate the AI is

## How accurate is the system?
On the 114 test images, the accuracy of the weighted vote was 88.6% (95% confidence interval 81.6 to 94.7%). In cross-validation on 613 other images, the accuracy was 86.6%. These numbers come from one public dataset from one hospital. The accuracy on other machines or patients is unknown and may be lower.

## How often does it miss a malignant image?
In the test, 26 of 30 malignant images were shown as malignant and 2 as possible malignant. The other 2 were wrongly shown as benign or normal. In cross-validation, 5 of 153 were wrongly shown as benign or normal. A benign result therefore does not exclude cancer.

## How often is there a false alarm?
In the test, 2 of 84 images without cancer were shown as malignant and 17 as possible malignant. This is the price of the rule that one malignant vote is enough for a warning.

## Is the result better when all models agree?
Yes. When all five models agreed, 85 of 89 test results were right. When only three agreed, 4 of 9 were right.
