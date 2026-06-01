# Country Happiness Prediction — Kaggle Competition

Predicting national happiness scores from 22 numerical features, built entirely in R.
Final submission scored **0.7588** on the public leaderboard (ranked first at the time of submission).

**Course:** Active Science, Sorbonne University Abu Dhabi
**Author:** Tala Walied

## Problem

Given a training set of 116 countries with 22 numerical features (X1–X22), predict the happiness score of unseen countries. The test set is split into a public leaderboard (15 countries) and a private leaderboard (30 countries).

## Approach

I worked through five families of models in order of increasing sophistication, using a single shared 5-fold cross-validation split so every model's CV score is directly comparable:

1. **Baselines and simple linear models** — to establish a floor.
2. **Variable selection** — stepwise AIC, lasso, and BIC.
3. **Robust regression** — to handle outlier countries.
4. **Non-linear and interaction models** — GAM smooths, lasso on pairwise interactions, GAM tensors.
5. **Tree-based models** — gradient boosting to capture interactions automatically.
6. **Ensembles** — averaging structurally diverse models for the final submission.

## Key findings from the data

- Happiness is approximately normal, so no transformation on the target was needed.
- Features X14, X21, and X22 are heavily skewed. One country had an X14 value around 5×10⁸, giving it a leverage of 1.0 in ordinary least squares.
- A signed-log transformation on X14 brought that leverage down from 1.0 to 0.067.
- Several features show clearly non-linear relationships with happiness, which motivated the GAM and tree-based models.

## Final result

The winning submission (**ZZ**) is an average of a gradient boosting model and a regularised model, chosen because the two make structurally different errors. It scored **0.7588** on the public leaderboard.

## How to run

The full pipeline is in `Tala_Walied_kaggle_competition.ipynb`. It expects three CSV files in the same folder: `Features_Train.csv`, `Output_Train.csv`, and `Features_Test.csv`.

R packages used: `glmnet`, `dplyr`, `tidyr`, `MASS`, `mgcv`, `gbm`, `ggplot2`.

```r
install.packages(c("glmnet", "dplyr", "tidyr", "MASS", "mgcv", "gbm", "ggplot2"))
```

Each model writes its own submission CSV. The random seed is fixed (`set.seed(13)`) so results are reproducible.
