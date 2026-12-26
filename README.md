# Heating demand and bankruptcy prediction

Can a model predict the heating load of a building whose design it has never seen? I revisited my first machine learning project to see what changes when related examples stay together during evaluation.

**Five nearest neighbors beat linear regression in four of five folds.** In the last fold, the error jumped to 7.61 against 5.37 for linear regression. Averaging the five scores makes the two models look almost interchangeable.

[Read the experiment report](REPORT.md) · [Explore the algorithms](scratch.py) · [Original algorithms](research/implementation.md) · [Class report](research/writeup.pdf)

![Distribution of heating load and mean absolute error on five groups of unseen designs](results/distribution.png)

The histogram shows two clusters of heating loads. The right panel tests whether nearby training examples remain useful when a whole design group is held out. A shorter distance to zero means a smaller error. In fold five the advantage reverses, so I would check the distances to the nearest training designs before relying on KNN for a new building.

## How the models work

| Model | Implementation | What to look for |
|---|---|---|
| Linear regression | Add an intercept and solve the least-squares system with NumPy | A single set of coefficients applies to every building. |
| K nearest neighbors | Rank training examples by squared distance and average the nearest five targets | Scaling changes which neighbors count. Binary labels turn the average into a vote. |
| Logistic regression | Convert a weighted sum to a probability and update weights by gradient descent | Each example contributes an error proportional to its predicted probability minus its label. |

The [NumPy code](scratch.py) implements training and prediction. Pandas handles tables, scikit-learn supplies grouped splits and [library comparisons](tabular.py), and [analyze.py](analyze.py) generates the figures.

## What changes when the target is a category?

The second task classifies companies from six qualitative indicators. Of 250 rows, 147 repeat earlier records. Grouping identical profiles prevents a model from seeing the same profile during both training and testing.

![Logistic regression missed five bankruptcies and raised one false alarm. KNN missed five and raised none.](results/errors.png)

Both models missed five of 107 bankruptcy cases. The extra false alarm from logistic regression accounts for the difference in total mistakes. The [report](REPORT.md) explains why the library KNN score differs and how to investigate it.

## Data

[Energy Efficiency](https://doi.org/10.24432/C51307) by Tsanas and Xifara and [Qualitative Bankruptcy](https://doi.org/10.24432/C52889) from UCI. These commands use macOS tar with RAR support. Alternatively extract the comma-separated data.txt manually.


The class report used an accuracy measure for regression. This revisit reports mean absolute error in heating-load units so the size of a miss is visible.

## Do the implementations agree?

![Heating load error for the training mean and the two NumPy models](results/chart.svg)

I passed the same training and validation arrays to both implementations in each of five grouped folds. Scores are unweighted fold means. Lower MAE and higher balanced accuracy are better.

| Task and model | NumPy | Library | Predictions differing |
|---|---:|---:|---:|
| Heating MAE · least squares | 3.7312 | 3.7312 | 0 / 768 |
| Heating MAE · 5-NN | 3.6217 | 3.6177 | 158 / 768 |
| Heating MAE · 5-NN with shared ordering | 3.6217 | 3.6217 | 0 / 768 |
| Bankruptcy balanced accuracy · 5-NN | 97.64% | 97.64% | 0 / 250 |
| Bankruptcy · logistic regression, PyTorch SGD | 97.30% | 97.30% | 0 / 250 |
| Bankruptcy · logistic regression, scikit-learn L-BFGS | 97.30% | 97.64% | 1 / 250 |

**Why the heating predictions differ.** Every disagreement occurred where neighbors five and six were tied to numerical precision. At that boundary, choosing a different building can change the average heating load. The standard scikit-learn brute-force search had a slight edge here. For a diagnostic check I supplied scikit-learn with ranks from NumPy’s stable distance sort. Uniform voting then matched throughout. That check shares the search order, so it only tests aggregation. Regression differences below 1e-8 are treated as agreement.

**Why compare logistic regression twice?** PyTorch mirrors the handwritten update with zero initialization, mean binary cross entropy, 1,000 full-batch steps, learning rate 0.2 and no penalty. The separate scikit-learn run uses the same objective with a different optimizer. It changed one decision. That small difference does not establish a general advantage.

[Comparison code](compare.py) · [Per-fold results](results/comparison.csv)

## Reproduce with Python 3.12

Run from the project root on macOS or Linux.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
mkdir -p data
curl -fL https://archive.ics.uci.edu/static/public/242/energy+efficiency.zip -o data/energy.zip
curl -fL https://archive.ics.uci.edu/static/public/281/qualitative+bankruptcy.zip -o data/bankruptcy.zip
unzip -p data/energy.zip > data/energy.xlsx
unzip -p data/bankruptcy.zip > data/data.rar
tar -xOf data/data.rar '*data.txt' > data/bankruptcy.csv
python tabular.py data/energy.xlsx data/bankruptcy.csv
python scratch.py data/energy.xlsx data/bankruptcy.csv
python -m pip install -r requirements-compare.txt
python compare.py data/energy.xlsx data/bankruptcy.csv
python analyze.py data/energy.xlsx data/bankruptcy.csv
python distributions.py data/energy.xlsx
```

## About this project

This is a revisit of a project I worked on at McGill University in COMP 551 with Maxim Boucher and Allison Mazurek. I implemented Task 2 and k-nearest neighbors, debugged the experiments and helped interpret the results.

The [original class write-up](research/writeup.pdf) and [submitted notebooks](research/notebooks/) are preserved as submitted. The Python scripts, tests and new figures are a later revisit. The installation steps above apply to those scripts. The notebooks retain their original paths and environment assumptions.
