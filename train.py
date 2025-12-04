import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

DATA_PATH = "data/telco_churn.csv"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "churn_model.pkl")


def load_data(path):
    print("[INFO] Loading dataset...")
    df = pd.read_csv(path)

    # Convert TotalCharges -> numeric (there are blanks)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"])

    # Convert Churn to binary
    df["Churn"] = df["Churn"].apply(lambda x: 1 if x.strip().lower() == "yes" else 0)

    # Drop ID column
    if "customerID" in df.columns:
        df = df.drop("customerID", axis=1)

    # Features / Target
    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    # Identify columns
    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

    print("[INFO] Categorical columns:", categorical_cols)
    print("[INFO] Numeric columns:", numeric_cols)

    return X, y, categorical_cols, numeric_cols


def build_models(categorical_cols, numeric_cols):

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("num", StandardScaler(), numeric_cols),
        ]
    )

    lr_model = Pipeline([
        ("preprocess", preprocessor),
        ("clf", LogisticRegression(max_iter=3000, random_state=42))
    ])

    rf_model = Pipeline([
        ("preprocess", preprocessor),
        ("clf", RandomForestClassifier(n_estimators=300, random_state=42))
    ])

    return lr_model, rf_model


def evaluate(model_name, model, X_train, X_test, y_train, y_test):
    print(f"\n[INFO] Training {model_name}...")
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)

    print(f"\n===== {model_name} Results =====")
    print("Accuracy:", round(acc, 4))
    print("F1-score:", round(f1, 4))
    print(classification_report(y_test, preds))

    return acc, f1, model


def main():

    X, y, categorical_cols, numeric_cols = load_data(DATA_PATH)

    print("[INFO] Splitting dataset...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    lr_model, rf_model = build_models(categorical_cols, numeric_cols)

    lr_acc, lr_f1, lr_trained = evaluate("Logistic Regression", lr_model, X_train, X_test, y_train, y_test)
    rf_acc, rf_f1, rf_trained = evaluate("Random Forest", rf_model, X_train, X_test, y_train, y_test)

    if rf_f1 > lr_f1:
        best_model = rf_trained
        best_name = "Random Forest"
    else:
        best_model = lr_trained
        best_name = "Logistic Regression"

    print(f"\n[INFO] Best model: {best_name}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)

    print(f"[INFO] Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
