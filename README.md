# Flight Price Prediction - Machine Learning Capstone Project

**Author:** Het Kikani  
**Domain:** Travel & Hospitality  

An end-to-end Data Science capstone project focusing on predicting flight ticket fares using historical data. This project includes data preprocessing, exploratory data analysis (EDA), feature engineering, testing multiple regression algorithms, evaluating them, and hosting a standalone local dashboard for fare prediction.

---

## 🖼️ Dashboard Screenshots

![Dashboard Overview](./Flight%20Price%20Prediction/DS11-1.png)

![Prediction Results & Model Info](./Flight%20Price%20Prediction/DS11-2.png)

![Dataset Overview & Exploratory Charts](./Flight%20Price%20Prediction/DS11-3.png)

![Analytics & Visualizations](./Flight%20Price%20Prediction/DS11-4.png)

---

## 📊 Project Architecture

1. **Jupyter Notebook (`Flight_Price_Prediction.ipynb`)**:
   - Detailed step-by-step EDA (price distribution, airline impact, source/destination pricing, timing, stops, correlation).
   - Data cleaning: Missing value imputation, duplicate removal, feature engineering (journey day/month/weekday, arrival/departure hours and minutes, duration in minutes).
   - Multi-model evaluation across 7 algorithms.
   - Feature Importance & Residual analysis for the best performing model.
2. **Standalone Dashboard (`app.py`)**:
   - Lightweight, standalone Python dashboard that runs locally and opens automatically in the browser.
   - Interactive prediction form matching the exact preprocessing pipeline of the model.
   - Features actual metrics (MAE, RMSE, $R^2$) loaded dynamically, a dataset overview, and static EDA visualizations.

---

## 📈 Model Performance & Comparison

We evaluated seven regression algorithms using standard metrics. The models are ranked below by highest $R^2$ Score and lowest Root Mean Squared Error (RMSE):

| Model | MAE (₹) | MSE | RMSE (₹) | $R^2$ Score |
| :--- | :---: | :---: | :---: | :---: |
| **XGBoost Regressor (Recommended)** | **773.22** | **2,187,445.50** | **1,479.00** | **0.8951** |
| **Extra Trees Regressor** | 640.76 | 2,409,824.80 | 1,552.36 | 0.8844 |
| **Random Forest Regressor** | 676.20 | 2,395,575.41 | 1,547.76 | 0.8851 |
| **Gradient Boosting Regressor** | 1,257.13 | 4,140,666.44 | 2,034.86 | 0.8014 |
| **Decision Tree Regressor** | 809.07 | 4,189,020.96 | 2,046.71 | 0.7991 |
| **Linear Regression** | 1,758.52 | 6,983,923.97 | 2,642.71 | 0.6650 |
| **AdaBoost Regressor** | 3,177.92 | 14,807,608.47 | 3,848.07 | 0.2898 |

### Key Business Insights
- **Airline Impact:** Jet Airways Business and premium airlines command the highest ticket prices, whereas budget carriers like IndiGo and SpiceJet offer much lower average fares.
- **Flight Duration & Stops:** Price increases in a strong non-linear fashion with the number of stops and the flight duration (`Duration_mins`).
- **Timing:** Early morning departures and late-night arrivals are priced slightly higher on average due to customer convenience and airline schedules.

---

## 🚀 How to Run

### Prerequisites
Make sure you have Python installed. You can install all dependencies using:
```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn openpyxl flask
```

### 1. Run the Dashboard
To start the standalone dashboard, execute the following command:
```bash
python app.py
```
This will start a local server at `http://127.0.0.1:5000/` and automatically open the application in your default web browser.

### 2. View the Notebook
Open `Flight_Price_Prediction.ipynb` in Jupyter Notebook or JupyterLab to inspect the full data science workflow, including the detailed exploratory graphs and step-by-step explanations.

---

## 📂 Project Structure
```text
├── app.py                      # Standalone Dashboard Application Server
├── Flight_Fare.xlsx            # Raw flight fare dataset
├── Flight_Price_Prediction.ipynb # Jupyter notebook containing the full workflow
├── Flight Price Prediction/    # Dashboard Screenshots
│   ├── DS11-1.png
│   ├── DS11-2.png
│   ├── DS11-3.png
│   └── DS11-4.png
├── .gitignore                  # Git ignore file for pycache and checkpoints
├── README.md                   # Project documentation
├── assets/
│   ├── css/
│   │   └── styles.css          # Student Capstone UI stylesheet
│   └── charts/                 # Auto-generated static chart images
├── models/                     # Saved model pickles & metadata
│   ├── xgboost_model.pkl       # Best performing trained XGBoost model
│   ├── feature_columns.pkl     # Dummy encoded feature columns schema
│   ├── model_metrics.pkl       # Serialized evaluation metrics
│   └── categories.pkl          # Dropdown option lists
└── utils/
    └── model_helper.py         # Helper for loading models and preprocessing inputs
```
