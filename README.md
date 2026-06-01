# Miami Housing Price Prediction

**MSc Machine Learning · DAT7303 · University of Greater Manchester · 2025**

## Summary

Compared 6 regression models to predict residential sale prices from
11 geospatial and structural features. Random Forest won with R² = 0.91.

## Model results

| Model | R² | Verdict |
|---|---|---|
| Linear Regression | 0.71 | Baseline |
| SVR Radial | 0.83 | Strong |
| SVR Linear | 0.74 | Marginal |
| SVR Polynomial | 0.79 | Moderate |
| Decision Tree | 0.76 | Unstable |
| **Random Forest** | **0.91** | **Winner** |

## Key insight

Ocean distance and land area dominate feature importance — proximity
to water drives Miami property prices more than structural quality.
Non-linear spatial relationships explain why Random Forest outperformed
all SVR variants.

## Tech stack
R · randomForest · caret · e1071 (SVR) · rpart · ggplot2

## How to run

1. Download dataset from Kaggle — see data/README_data.md
2. Open miami_housing_prediction.R in RStudio
3. Run all — outputs saved to outputs/
