# House Price Prediction

A beginner Machine Learning project that predicts house prices using the **Kaggle House Prices – Advanced Regression Techniques** dataset.

## Project Overview

The goal of this project is to explore housing data, prepare it for Machine Learning, train a regression model, and evaluate its predictions.

## Dataset

- **Source:** Kaggle – House Prices: Advanced Regression Techniques
- **Training data:** 1,460 rows and 81 columns
- **Target variable:** `SalePrice`

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Kaggle Notebooks

## Project Workflow

1. Load and explore the dataset.
2. Analyze numerical and categorical features.
3. Handle missing values.
4. Encode categorical variables using One-Hot Encoding.
5. Separate features (`X`) and target (`y`).
6. Split the data into training and testing sets.
7. Train a Linear Regression model.
8. Make predictions and evaluate the model.

## Model Performance

The project uses **Linear Regression** as its baseline model.

| Metric | Result |
|---|---:|
| MAE | 21,108.26 |
| RMSE | 65,389.72 |
| R² Score | 0.443 |

These results provide a baseline for future improvements.

## Repository Structure

```text
House-Price-Prediction/
│
├── house_price_prediction.ipynb
├── house_price_model.pkl
├── notes.md
├── README.md
│
└── dataset/
    ├── train.csv
    ├── test.csv
    ├── data_description.txt
    └── sample_submission.csv
```

*The dataset folder is optional. Check Kaggle's dataset terms before redistributing the files.*

## Future Improvements

- Try Random Forest Regression.
- Compare different regression models.
- Improve data preprocessing.
- Tune model parameters.
- Improve prediction accuracy.
- Generate a Kaggle submission.

## Project Status

**Baseline model completed.** Further improvements are planned.

---

Created as a learning project to practice the fundamentals of Machine Learning.