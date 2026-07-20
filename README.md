# Medical Insurance Cost Prediction — Multiple Linear Regression

## Objective
Build a Multiple Linear Regression model that estimates a customer's medical insurance
`charges` from their personal and health-related information (age, sex, BMI, number of
children, smoking status, and region), and evaluate how well a linear model explains
insurance pricing.

## Dataset
**Medical Cost Personal Insurance Dataset** (Kaggle)
🔗 https://www.kaggle.com/datasets/mirichoi0218/insurance

- 1,338 records, 7 columns
- Features: `age`, `sex`, `bmi`, `children`, `smoker`, `region`
- Target: `charges`

> The raw dataset (`insurance.csv`) is **not included** in this repository per the
> assignment instructions. Download it from Kaggle directly, or via `kagglehub`:
> ```python
> import kagglehub
> path = kagglehub.dataset_download("mirichoi0218/insurance")
> ```

## Libraries Used
- `pandas` — data loading and manipulation
- `numpy` — numerical operations
- `matplotlib`, `seaborn` — visualization
- `scikit-learn` — train/test split, `LinearRegression`, evaluation metrics

## Methodology
1. **Data Understanding** — loaded the dataset, inspected the first five records, and
   classified columns into numerical features (`age`, `bmi`, `children`), categorical
   features (`sex`, `smoker`, `region`), and the target variable (`charges`).
2. **Data Preprocessing**
   - Checked for missing values (none found) and duplicate rows (one duplicate dropped).
   - Encoded `sex` and `smoker` with label encoding (binary categories).
   - Encoded `region` with one-hot encoding (`drop_first=True`) since it has 4 nominal
     categories.
   - Split the data into 80% training / 20% testing (`random_state=42`).
3. **Model Development** — trained a `LinearRegression` model from scikit-learn on the
   training set and generated predictions on the held-out test set.
4. **Model Evaluation** — computed MAE, MSE, RMSE, and R² on the test set, and produced
   an Actual vs Predicted scatter plot plus a residual plot for diagnostics.

## Results

| Metric | Value |
|---|---|
| MAE  | $4,177.05 |
| MSE  | 35,478,020.68 |
| RMSE | $5,956.34 |
| R² Score | 0.8069 |

**Learned coefficients (sorted by magnitude):**

| Feature | Coefficient |
|---|---|
| smoker | +23,077.76 |
| region_southeast | −838.92 |
| region_southwest | −659.14 |
| children | +533.01 |
| region_northwest | −391.76 |
| bmi | +318.70 |
| age | +248.21 |
| sex | −101.54 |

**Actual vs Predicted Charges**

![Actual vs Predicted](actual_vs_predicted.png)

### Observations
1. **Smoking status dominates the model.** The `smoker` coefficient (~$23,078) dwarfs
   every other feature — smokers are billed dramatically more than non-smokers of
   similar age, BMI, and family size.
2. **The model explains most of the variance (R² ≈ 0.81)** but the Actual vs Predicted
   plot shows a distinct upper cluster of points below the diagonal — the model tends
   to **underestimate** charges for high-BMI smokers, because the true relationship
   involves an interaction between `smoker` and `bmi` that a purely additive linear
   model cannot represent.
3. **Age and BMI contribute smaller, steady positive effects**, while `sex` and
   `region` have comparatively minor influence on predicted charges.

## Conclusion
This project applied Multiple Linear Regression to predict medical insurance charges
from demographic and health attributes. After preprocessing (encoding `sex`, `smoker`,
and `region`) and an 80/20 train-test split, the model achieved an R² of about 0.81,
showing that a linear combination of these features explains most of the variation in
charges. The clearest finding is that **smoking status is the dominant driver of cost**,
followed by **age** and **BMI**, while `sex` and `region` play a much smaller role.
However, Linear Regression assumes a strictly additive, linear relationship between
features and the target. In reality, charges rise sharply through the **interaction of
smoking and high BMI** — a non-linear, multiplicative effect that a plain linear model
cannot capture — leading to underestimation for high-risk smokers. This is a key
limitation, and techniques like polynomial/interaction features or tree-based models
(Random Forest, Gradient Boosting) could improve accuracy for this dataset.

## Repository Structure
```
.
├── Assignment-1.ipynb   # Full analysis: EDA, preprocessing, model, evaluation
├── README.md            # This file
├── actual_vs_predicted.png
└── residual_plot.png
```