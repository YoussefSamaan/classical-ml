# What the average hides

[Project overview](README.md) · [Fold-level data](results/folds.csv) · [Original coursework](research/writeup.pdf)

This rerun asks how well simple models transfer to unfamiliar inputs. The 2023 report documents the original coursework. All results below come from the new Python scripts.

## 1. Predicting heating load

The 768 configurations include variations in orientation and glazing. I held out whole groups defined by relative compactness (X1), a proxy for building geometry. Within each fold, only the training examples determine the mean and standard deviation used for scaling.

Mean absolute error measures how far predictions miss the reference value on average. Lower is better.

| Fold | Test rows | Least squares | Five neighbors |
|---|---:|---:|---:|
| 1 | 192 | 4.01 | 3.41 |
| 2 | 192 | 3.42 | 2.27 |
| 3 | 128 | 1.12 | 0.46 |
| 4 | 128 | 4.73 | 4.37 |
| 5 | 128 | 5.37 | 7.61 |
| Equal-weight fold mean | 768 total | 3.73 | 3.62 |

A predictor that always returns the training mean scored 9.38. Both models beat it. The gap between the models is only 0.11, much smaller than the variation across held-out groups.

![Predicted versus reference heating load](results/predictions.png)

**Next experiment.** For each held-out configuration, compare its distance to the fifth neighbor with its prediction error. That would test whether fold five contains unusually isolated designs. The current scores alone cannot answer that question.

## 2. Classifying bankruptcy

I grouped the six categorical inputs before splitting, then learned the one-hot columns on each training fold. Balanced accuracy averages the recall of the two classes. The table averages those scores equally across five folds. The figure pools individual predictions, so its totals weight larger folds more heavily.

| Model | NumPy implementation | scikit-learn |
|---|---:|---:|
| Logistic regression | 97.30% | 97.64% |
| Five neighbors | 97.64% | 99.66% |

![Pooled held-out predictions by actual and predicted class](results/errors.png)

The library logistic model uses regularization while the gradient descent implementation does not. For neighbors, one-hot vectors often have equal distances. The NumPy code resolves ties by training row order. To check whether ties explain the gap, compare each implementation’s neighbor indices at the fifth-neighbor boundary and repeat after shuffling the training rows.

Only 103 distinct records remain after removing exact repeats. These results describe this dataset and provide limited evidence about new companies.

[NumPy output](results/scratch.txt) · [Library output](results/metrics.txt) · [Reproduction instructions](README.md#reproduce-with-python-312)
