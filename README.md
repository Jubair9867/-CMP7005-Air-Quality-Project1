# CMP7005 Beijing Air Quality Data Analysis

## Project Overview
This project analyses Beijing air quality data from four selected monitoring stations: Dongsi, Tiantan, Changping and Huairou. The project includes data handling, exploratory data analysis, machine-learning based PM2.5 prediction, GUI application development and GitHub version control.

## Selected Stations
- Urban stations: Dongsi and Tiantan
- Suburban stations: Changping and Huairou

## Main Tasks
1. Data selection and handling
2. Exploratory data analysis
3. Data preprocessing
4. PM2.5 prediction model development
5. Streamlit GUI application
6. Version control using GitHub

## Files
- `cleaned_beijing_air_quality.csv` - cleaned merged dataset
- `model_performance_results.csv` - model evaluation results
- `pm25_predictions.csv` - actual and predicted PM2.5 values
- `pm25_random_forest_model.pkl` - trained Random Forest model
- `app.py` - Streamlit application
- `air_quality_analysis.ipynb` - main analysis notebook

## How to Run the Application
Install the required libraries:

```bash
pip install streamlit pandas matplotlib seaborn scikit-learn joblib
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## Model Summary
The Random Forest Regressor was selected as the final model because it achieved better performance than Linear Regression, with lower MAE and RMSE and a higher R2 score.

## Author
Student project for CMP7005 Programming for Data Analysis.
This repository includes the final notebook, cleaned dataset, model outputs and Streamlit application.
