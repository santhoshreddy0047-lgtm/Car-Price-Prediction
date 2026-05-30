# Car Price Prediction — Multiple Linear Regression

A complete end-to-end regression project that predicts the price of used cars based on features like mileage, engine size, brand, body type, and car age.

---

## What This Project Does

The notebook walks through every step of building a regression model from scratch — starting from raw, messy data and ending with a saved model that can predict prices for cars it has never seen before.

The main focus is on doing each step correctly and being able to explain why each decision was made, not just running functions and hoping the results look good.

---

## Dataset

**File:** `car_price_prediction.csv`  
**Rows:** 4,345  

| Column | Description |
|---|---|
| Brand | Car manufacturer (BMW, Toyota, Audi, etc.) |
| Price | Listed selling price (target variable) |
| Body | Body type — sedan, crossover, van, hatch, etc. |
| Mileage | Distance driven in thousands of km |
| EngineV | Engine volume in litres |
| Engine Type | Fuel type — Petrol, Diesel, Gas, Other |
| Registration | Whether the car is registered (yes/no) |
| Year | Year of manufacture |
| Model | Specific model name |

---

## Project Workflow

### 1. Data Loading and Exploration

Load the CSV, check shapes, data types, missing value counts, and basic statistics. The goal here is to understand what the data looks like before touching it.

### 2. Data Cleaning

- Dropped the `Model` column — too many unique string values with no consistent pattern useful for regression
- Removed rows where `Price` or `EngineV` were missing, since these are the target variable and a core feature
- Removed duplicate rows and reset the index

### 3. Outlier Removal

Each numerical feature was treated individually based on its distribution and domain knowledge:

- **Price** — removed the top 1% (extreme luxury listings that don't represent the typical used car market)
- **Mileage** — removed the top 1% (unusually high odometer readings)
- **EngineV** — hard cap at 6.5 litres; values like 99 or 99.99 in the data are obvious entry errors, not real engine sizes
- **Year** — removed the bottom 1% (very old cars that are statistical outliers in a used car dataset)

### 4. OLS Assumption Check

Before any transformation, scatter plots were created for Price vs Year, Price vs EngineV, and Price vs Mileage. The curved relationships visible in these plots indicate that a log transformation on the target variable is needed.

### 5. Log Transformation

Applied `np.log()` to the Price column. After transformation, the same scatter plots show much clearer linear relationships — which is what linear regression assumes. The raw Price column was then dropped and `log_price` became the target.

### 6. Feature Engineering

Converted `Year` into `car_age`:

```python
car_age = datetime.now().year - Year
```

Using `datetime.now().year` instead of a hardcoded number means the feature stays accurate without manual updates.

### 7. Multicollinearity Check — VIF

Variance Inflation Factor was checked for the three numerical features. `Year` had the highest VIF because older cars tend to have higher mileage — the two features were explaining each other. Replacing `Year` with `car_age` resolved this.

A VIF below 5 is generally acceptable for regression. After replacing Year with car_age, all three numerical features were within acceptable range.

### 8. Encoding and Scaling

Categorical columns (Brand, Body, Engine Type, Registration) were one-hot encoded using `pd.get_dummies()` with `drop_first=True` to avoid the dummy variable trap.

All features were then standardized using `StandardScaler`. This matters because features like Mileage (range: 0–500k) and EngineV (range: 0–6.5) are on completely different scales — without scaling, the model assigns unfair importance to whichever feature has the largest numbers.

### 9. Train-Test Split

80% training, 20% testing, with `random_state=42` for reproducibility.

### 10. Model Training and Evaluation

Trained a `LinearRegression` model from scikit-learn. Evaluated on both train and test sets to check for overfitting:

| Metric | Description |
|---|---|
| R2 Score | Percentage of variance explained by the model |
| MAE | Average absolute difference between predicted and actual |
| RMSE | Root mean squared error — penalizes large errors more |
| CV Score | 5-fold cross-validation mean R2 (consistency check) |

### 11. Residual Analysis

Residuals (actual − predicted) were plotted as a histogram and as a scatter against predicted values. A bell-shaped distribution centered at zero confirms the linear regression assumptions are met. A mean residual close to zero means the model is not systematically over- or under-predicting.

### 12. Prediction Comparison Table

Predictions were converted back from log scale using `np.exp()` and compared against actual prices. The percentage error for each test row was calculated:

```python
difference_pct = abs((actual - predicted) / actual) * 100
```

This gives a concrete sense of accuracy — not just a single R2 number, but how far off each individual prediction was.

### 13. Model Saving

The model, scaler, and feature column list are all saved together in one file:

```python
joblib.dump({"model": model, "scaler": scaler, "features": inputs.columns.tolist()}, "car_price_model.pkl")
```

Saving the scaler and feature list alongside the model is important. When predicting on new data later, you need to apply the exact same scaling and ensure columns are in the exact same order as during training.

### 14. Predicting a New Car

```python
new_car = pd.DataFrame({
    "Mileage": [120], "EngineV": [2.0], "car_age": [5],
    "Brand": ["Toyota"], "Body": ["crossover"],
    "Engine Type": ["Petrol"], "Registration": ["yes"]
})
```

The new car goes through the same encoding → scaling → prediction pipeline, and the log output is converted back to a real price with `np.exp()`.

---

## Technologies Used

- Python 3.10
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- statsmodels
- joblib

---

## Project Structure

```
Car_Price_Prediction/
│
├── Car_Price_Prediction.ipynb   # Main notebook — all steps documented
├── car_price_prediction.csv     # Raw dataset
├── car_price_model.pkl          # Saved model (generated after running the notebook)
├── requirements.txt             # Python dependencies
└── README.md
```



## Results

The model explains a strong portion of the variance in used car prices. Cross-validation confirms consistent performance across different data splits, meaning the model is not overfit to the training data.

The most influential features were brand (premium brands like BMW and Mercedes show higher positive weights), engine volume, and car age. Mileage had a negative weight — higher mileage cars are priced lower, which matches real-world expectations.