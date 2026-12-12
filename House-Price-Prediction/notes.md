---
status: In Progress
tags:
- Machine-Learning
- Python
- Kaggle
- Regression
title: House Price Prediction
---

# 🏠 House Price Prediction

## 1. Project Goal

Build a **Machine Learning model** that predicts house prices based on
house features such as area, quality, and location.

**Dataset:** [House Prices - Advanced Regression
Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)

------------------------------------------------------------------------

## 2. Data Loading & Understanding

### Libraries

``` python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
```

### Load Dataset

``` python
df = pd.read_csv('train.csv')
```

### Dataset Information

-   Rows: `1460`
-   Columns: `81`
-   Numerical columns: `38`
-   Categorical columns: `43`

### Useful commands

  Command       Purpose
  ------------- -----------------------------
  `df.head()`   Display first rows
  `df.info()`   Show columns and data types
  `df.shape`    Show rows and columns

------------------------------------------------------------------------

## 3. Exploratory Data Analysis (EDA)

### Missing Values

Find missing values:

``` python
df.isnull().sum()
```

Calculate missing percentages:

``` python
missing_percent = (df.isnull().sum() / len(df)) * 100
```

### Correlation

Measure the relationship between numerical features and `SalePrice`:

``` python
numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns

correlations = df[numerical_cols].corr()['SalePrice']
correlations.sort_values(ascending=False)
```

Important positive correlations:

  Feature         Correlation
  ------------- -------------
  OverallQual            0.79
  GrLivArea              0.71
  GarageCars             0.64
  GarageArea             0.62
  TotalBsmtSF            0.61

### Visualization

-   **Heatmap:** Visualize correlations between numerical features.
-   **Scatterplot:** Visualize the relationship between two variables.

------------------------------------------------------------------------

## 4. Data Cleaning

### Remove ID

``` python
df = df.drop('Id', axis=1)
```

Removed `Id` because it is an identifier, not a useful house feature.

### Handle Missing Values

-   Fill missing categorical values representing absent features with
    `'None'`.
-   Fill `LotFrontage` with its median.
-   Fill `MasVnrArea` and `GarageYrBlt` with `0`.
-   Fill `Electrical` with its mode.

Check missing values:

``` python
df.isnull().sum().sum()
```

Result: `0`

------------------------------------------------------------------------

## 5. Categorical Encoding

### One-Hot Encoding

**Problem:** Machine Learning models generally need numerical input, but
our dataset contains categorical text values.

**Solution:** Convert categorical columns into numerical columns
containing `0` and `1`.

``` python
categorical_cols = df.select_dtypes(include=['object']).columns

df = pd.get_dummies(
    df,
    columns=categorical_cols,
    dtype=int
)
```

Result:

-   Before encoding: `81` columns.
-   After encoding: `303` columns.

------------------------------------------------------------------------

## 6. Features (X) and Target (y)

Separate input features from the target:

``` python
X = df.drop('SalePrice', axis=1)
y = df['SalePrice']
```

-   **X (Features):** House information used to make predictions.
-   **y (Target):** The actual house prices we want to predict.

Shapes:

-   X: `(1460, 302)`
-   y: `(1460,)`

------------------------------------------------------------------------

## 7. Train/Test Split

Split the dataset into training and testing sets:

``` python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

  Parameter           Meaning
  ------------------- -------------------------------------
  `test_size=0.2`     20% for testing, 80% for training
  `random_state=42`   Makes the random split reproducible

Results:

  Set          Samples
  ---------- ---------
  Training        1168
  Testing          292
  Total           1460

------------------------------------------------------------------------

## 8. Model Training

### Linear Regression

First model used: **Linear Regression**.

``` python
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)
```

-   `LinearRegression()`: Create the model.
-   `fit()`: Train the model using features and actual prices.

------------------------------------------------------------------------

## 9. Prediction

Use the trained model to predict prices:

``` python
y_pred = model.predict(X_test)
```

-   `X_test`: Features of the test houses.
-   `y_pred`: Prices predicted by the model.

------------------------------------------------------------------------

## 10. Model Evaluation

We used three metrics to evaluate the model.

``` python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
```

### Results

  Metric     Result Meaning
  -------- -------- -----------------------------------
  MAE        21,108 Average absolute prediction error
  RMSE       65,390 Penalizes large errors more
  R²          0.443 Explains 44.3% of price variation

### Interpretation

-   MAE: Predictions differ from actual prices by about 21,108 on
    average.
-   RMSE: The relatively high value suggests some large prediction
    errors.
-   R²: The model explains approximately 44.3% of the variation in house
    prices.

**Conclusion:** Linear Regression is our baseline model. Its performance
can potentially be improved.

------------------------------------------------------------------------

## 11. Important Machine Learning Terms

  -----------------------------------------------------------------------
  Term                                Definition
  ----------------------------------- -----------------------------------
  Dataset                             Collection of data

  Features (X)                        Input variables

  Target (y)                          Value to predict

  EDA                                 Exploratory Data Analysis

  Missing Values                      Empty or unavailable values

  Encoding                            Converting categorical data into
                                      numerical data

  Training                            Teaching the model using data

  Prediction                          Estimating unknown values

  Evaluation                          Measuring model performance

  Overfitting                         When a model performs well on
                                      training data but poorly on unseen
                                      data

  Regression                          Predicting a continuous numerical
                                      value
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 12. Project Progress

-   [x] Load dataset
-   [x] Understand dataset
-   [x] Exploratory Data Analysis
-   [x] Handle missing values
-   [x] One-Hot Encoding
-   [x] Separate Features and Target
-   [x] Train/Test Split
-   [x] Train Linear Regression
-   [x] Make predictions
-   [x] Evaluate the model
-   [ ] Try Random Forest Regressor
-   [ ] Compare models
-   [ ] Improve model performance
-   [ ] Generate Kaggle submission

**Current Status:** Baseline model completed --- Linear Regression.
