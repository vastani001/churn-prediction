# 📞 Telco Customer Churn Prediction (Machine Learning)

A complete end-to-end Machine Learning project that predicts whether a telecom customer will **churn** (leave the service) or **stay**.  
Built using **Python**, **Pandas**, **Scikit-Learn**, and **ML pipelines**.

This project is fully beginner-friendly, includes a clean model training pipeline, and provides a **simple CLI prediction system**.

---

## 🚀 Features

- Clean preprocessing pipeline  
- Handles missing values + encodes all categorical features  
- Scaling for numeric columns  
- Trains both Logistic Regression & Random Forest  
- Automatically selects the best model  
- Saves trained model using Joblib  
- User-friendly CLI app for churn prediction  
- Fully compatible with the standard Kaggle Telco dataset  
- Perfect for portfolio or resume projects  

---

## 📂 Project Structure

```
churn-prediction/
│
├── data/
│   └── telco_churn.csv
│
├── models/
│   └── churn_model.pkl
│
├── train.py
├── predict.py
└── README.md
```

---

## 📊 Dataset

Dataset used:  
**Telco Customer Churn — Kaggle**  
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Contains **7,043 customer records**, with fields such as:

- Gender  
- SeniorCitizen  
- Partner / Dependents  
- Tenure  
- InternetService  
- StreamingTV / Movies  
- Contract Type  
- Billing & Payment Method  
- MonthlyCharges  
- TotalCharges  
- Churn (Target)

---

## ⚙️ Installation

Install dependencies:

```bash
pip install pandas numpy scikit-learn joblib
```

---

## 🧠 Training the Model

Run:

```bash
python train.py
```

This will:

✔ Load and clean the dataset  
✔ Encode categorical variables  
✔ Scale numeric variables  
✔ Train Logistic Regression & Random Forest  
✔ Select best model  
✔ Save it to `models/churn_model.pkl`  

---

## 🔍 Predicting Customer Churn

Run:

```bash
python predict.py
```

You will be asked simple multiple-choice questions like:

```
Gender (0=Female, 1=Male)
Phone service (0=No, 1=Yes)
Contract type (0=Month-to-month, ...)
Monthly charges?
Total charges?
```

Output example:

```
=== RESULT ===
⚠️ Customer is LIKELY to CHURN
Probability: 0.82
```

or

```
=== RESULT ===
✅ Customer is likely to STAY
Probability: 0.91
```

---

## 🏗️ Model Details

- Logistic Regression (baseline)
- Random Forest (primary performer)
- OneHotEncoder for categorical data
- StandardScaler for numeric features
- Best model chosen based on F1-score

---

## 🔮 Future Enhancements

- Deploy using Streamlit
- Visual EDA dashboard
- Add XGBoost model
- Hyperparameter tuning
- Interactive web UI

---

## 👨‍💻 Author

**Vastani Yash**  
GitHub: https://github.com/vastani001

---

## ⭐ If this helped you, don't forget to star the repo!
