# Car Price Prediction Using Multiple Linear Regression

This project predicts the selling price of used cars using Multiple Linear Regression. The goal is to understand how factors such as brand, mileage, engine size, fuel type, registration status, and vehicle age influence car prices and to build a model that can estimate the value of unseen vehicles.

## Project Overview

Used car prices are influenced by multiple factors, making price estimation a challenging task. This project follows a complete machine learning workflow, starting from data cleaning and exploratory analysis through model building, evaluation, and prediction.

The focus is not only on building a predictive model but also on understanding the data and validating the assumptions required for linear regression.

## Dataset

**Dataset:** car_price_prediction.csv

The dataset contains information about used cars, including:

* Brand
* Body Type
* Mileage
* Engine Volume
* Engine Type
* Registration Status
* Year of Manufacture
* Price (Target Variable)

## Project Workflow

### Data Exploration

* Loaded and inspected the dataset
* Checked data types and missing values
* Analyzed feature distributions
* Explored relationships between variables

### Data Cleaning

* Removed duplicate records
* Handled missing values
* Dropped high-cardinality features that were not useful for regression
* Reset indices after filtering operations

### Outlier Treatment

Outliers were removed using distribution analysis and domain knowledge:

* Top 1% of Price values
* Top 1% of Mileage values
* Invalid Engine Volume values
* Extremely old vehicle records

### Feature Engineering

Created a new feature:

```python
car_age = current_year - Year
```

This provides a more meaningful representation of vehicle age than the original year column.

### Log Transformation

Applied logarithmic transformation to the target variable to reduce skewness and improve linearity.

```python
log_price = np.log(Price)
```

### Multicollinearity Check

Variance Inflation Factor (VIF) was used to identify highly correlated features and ensure model stability.

### Encoding and Scaling

* One-Hot Encoding for categorical features
* StandardScaler for feature normalization

### Model Training

Used:

```python
LinearRegression()
```

with:

* 80% Training Data
* 20% Testing Data

### Model Evaluation

The model was evaluated using:

* R² Score
* Mean Absolute Error (MAE)
* Root Mean Squared Error (RMSE)
* Cross Validation Score

### Residual Analysis

Residual plots were analyzed to verify that model assumptions were reasonably satisfied.

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-Learn
* StatsModels
* Joblib
* Jupyter Notebook

## Project Structure

```text
Car_Price_Prediction/
│
├── Car_Price_Prediction.ipynb
├── car_price_prediction.csv
├── requirements.txt
└── README.md
```

## Key Insights

* Premium brands generally command higher prices.
* Mileage has a negative relationship with price.
* Newer cars tend to retain higher market value.
* Engine size contributes positively to vehicle pricing.
* Log transformation significantly improved model performance and interpretability.

## Future Improvements

* Compare Multiple Linear Regression with advanced regression models
* Implement XGBoost and Random Forest Regression
* Build a web application for real-time predictions
* Deploy the model using FastAPI or Flask

## Author

Santhosh Reddy

GitHub: https://github.com/santhoshreddy0047-lgtm
