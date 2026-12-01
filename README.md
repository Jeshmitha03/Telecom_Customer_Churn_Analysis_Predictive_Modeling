
# Telecom Customer Churn Analysis & Predictive Modeling

## Project Overview

This project focuses on analyzing customer churn in the telecommunications industry and developing a Machine Learning model to predict customers who are likely to discontinue their services.

The project combines Exploratory Data Analysis (EDA), data preprocessing, Machine Learning, model evaluation, hyperparameter tuning, threshold optimization, and an interactive Streamlit dashboard.

## Objectives

- Analyze customer demographics and service usage.
- Identify patterns associated with customer churn.
- Perform data cleaning and preprocessing.
- Train and evaluate Machine Learning models.
- Optimize the classification threshold.
- Predict churn probability for individual customers.
- Support batch predictions using CSV uploads.

## Dataset

**Dataset:** IBM Telco Customer Churn Dataset

- Total records: 7,043
- Total features: 21
- Target variable: `Churn`
- Churn classes: Yes and No

The dataset contains customer information, subscribed services, contract details, billing information, and churn status.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Plotly
- Joblib
- Jupyter Notebook

## Machine Learning Workflow

1. Dataset collection and initial inspection
2. Data cleaning and preprocessing
3. Exploratory Data Analysis
4. Feature engineering and encoding
5. Train-test split with stratification
6. Model development and comparison
7. Cross-validation
8. Random Forest hyperparameter tuning
9. Classification threshold optimization
10. Model evaluation and error analysis
11. Model serialization
12. Streamlit application development

## Final Model

**Selected Model:** Tuned Random Forest Classifier

**Decision Threshold:** 0.30

### Test Set Performance

| Metric | Score |
|---|---:|
| Accuracy | 0.759 |
| Precision | 0.532 |
| Recall | 0.775 |
| F1 Score | 0.631 |
| ROC-AUC | 0.843 |
| PR-AUC | 0.648 |

The classification threshold was selected using out-of-fold training predictions with an emphasis on identifying more potential churn customers.

At the selected threshold, the model identifies more churners at the cost of additional false positives.

## Streamlit Application

The interactive dashboard supports:

- Individual customer churn prediction
- Churn probability estimation
- Customer risk categorization
- Probability gauge visualization
- Customer retention recommendations
- CSV template download
- Batch customer churn prediction
- Downloadable prediction reports

## Run the Application Locally

### 1. Clone the repository

```bash
git clone https://github.com/Jeshmitha03/Telecom-Customer-Churn-Analysis-Predictive-Modeling.git
```

### 2. Navigate to the project folder

```bash
cd Telecom-Customer-Churn-Analysis-Predictive-Modeling
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run Streamlit

```bash
python -m streamlit run dashboard/app.py
```

## Project Structure

```text
Telecom-Customer-Churn-Analysis-Predictive-Modeling/
│
├── dashboard/
│   └── app.py
│
├── models/
│   └── final_churn_model.joblib
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│
├── reports/
├── outputs/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Key Insights

- Month-to-month contracts show a higher churn rate.
- Electronic check payment is associated with higher churn.
- Fiber optic internet customers show a higher churn rate.
- Customers with shorter tenure tend to have higher churn.
- Online security and technical support subscriptions are associated with lower churn.

These are observed associations in the dataset and should not be interpreted as causal relationships.

## Limitations

- Predictions are estimates based on historical customer data.
- The model may produce false positives and false negatives.
- The test set has been used for multiple exploratory evaluations; reported test performance should be interpreted accordingly.
- Retention recommendations are illustrative and require business validation.

## Future Improvements

- Advanced model explainability
- Improved input validation
- Model monitoring
- Automated retraining
- Cloud deployment
- Customer segmentation
- Retention campaign optimization

## Author

**Jeshmitha J.**

GitHub: https://github.com/Jeshmitha03

LinkedIn: https://www.linkedin.com/in/jeshmitha03
