# House Price Prediction using Machine Learning

This project predicts house prices using **Linear Regression** based on property features such as:

- Bathroom
- Balcony
- Floor
- Carpet Area
- Furnishing
- Status

The model processes real estate data and estimates property prices in **Indian Rupees (₹)**.

---

#  Project Overview

Real estate price prediction helps buyers, sellers, and investors estimate property values based on available features.

This project demonstrates:

- Data Cleaning
- Feature Engineering
- Categorical Encoding
- Feature Scaling
- Linear Regression Modeling
- Model Evaluation

---

# Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn


---

#  Machine Learning Workflow

### 1 Data Cleaning
- Removed rows with missing price values
- Converted Indian currency format (`Cr`, `Lac`) into numeric values

### 2 Feature Extraction
Extracted numeric values from columns such as:

- Carpet Area
- Floor
- Balcony
- Bathroom

### 3 Encoding
Categorical features encoded using **LabelEncoder**

```
Furnishing
Status
```

### 4 Feature Scaling
Features standardized using **StandardScaler**

### 5 Model Training
Model used:

```
Linear Regression
```

Dataset split:

```
80% Training
20% Testing
```

---

#  Model Performance

Example results:

| Metric | Value |
|------|------|
| R² Score | 0.78 |
| RMSE | ₹XX |
| MAE | ₹XX |

---

#  Output Results

### Model Performance

![Model Performance](outputs/model_performance.png)

### Sample Predictions

![Sample Predictions](outputs/sample_predictions.png)

---
---

# Sample Prediction Output

```
Sample 1

Bathroom : 2
Balcony : 1
Floor : 3
Carpet Area : 1200

Actual Price : ₹85,00,000
Predicted Price : ₹82,50,000
Error : 2.9%
```

---

#  Future Improvements

- Use **Random Forest Regressor**
- Use **XGBoost**
- Add **Location based features**
- Deploy using **Streamlit Web App**
- Add **Data Visualization**

---

