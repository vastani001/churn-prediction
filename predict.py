import joblib
import pandas as pd

MODEL_PATH = "models/churn_model.pkl"

def ask_str(prompt, options):
    """Returns string labels (for categorical columns)"""
    print("\n" + prompt)
    for i, text in enumerate(options):
        print(f"{i}: {text}")
    while True:
        x = input("Enter number: ").strip()
        if x.isdigit() and int(x) in range(len(options)):
            return options[int(x)]
        print("Invalid choice, try again.")

def ask_num(prompt):
    """Returns numeric values (for numeric columns)"""
    while True:
        try:
            return float(input(prompt))
        except ValueError:
            print("Enter a valid number.")

def ask_binary(prompt):
    """Returns 0/1 for numeric binary fields like SeniorCitizen."""
    print("\n" + prompt)
    print("0: No")
    print("1: Yes")
    while True:
        x = input("Enter number (0 or 1): ").strip()
        if x in ["0", "1"]:
            return int(x)
        print("Invalid input. Enter 0 or 1.")

def main():
    print("[INFO] Loading model...")
    model = joblib.load(MODEL_PATH)
    print("[INFO] Model loaded!")

    print("\n=== TELCO CUSTOMER CHURN PREDICTION ===\n")

    while True:
        go = input("Press ENTER to continue, q to quit: ")
        if go == "q":
            break

        gender = ask_str("Gender:", ["Female", "Male"])
        SeniorCitizen = ask_binary("Is Senior Citizen?")
        Partner = ask_str("Has Partner?", ["No", "Yes"])
        Dependents = ask_str("Has Dependents?", ["No", "Yes"])

        tenure = ask_num("Tenure (months): ")

        PhoneService = ask_str("Phone Service:", ["No", "Yes"])
        MultipleLines = ask_str("Multiple Lines:", ["No", "Yes", "No phone service"])

        InternetService = ask_str("Internet Service:", ["DSL", "Fiber optic", "No"])
        OnlineSecurity = ask_str("Online Security:", ["No", "Yes", "No internet service"])
        OnlineBackup = ask_str("Online Backup:", ["No", "Yes", "No internet service"])
        DeviceProtection = ask_str("Device Protection:", ["No", "Yes", "No internet service"])
        TechSupport = ask_str("Tech Support:", ["No", "Yes", "No internet service"])
        StreamingTV = ask_str("Streaming TV:", ["No", "Yes", "No internet service"])
        StreamingMovies = ask_str("Streaming Movies:", ["No", "Yes", "No internet service"])

        Contract = ask_str("Contract Type:", ["Month-to-month", "One year", "Two year"])
        PaperlessBilling = ask_str("Paperless Billing:", ["No", "Yes"])
        PaymentMethod = ask_str("Payment Method:", [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ])

        MonthlyCharges = ask_num("Monthly Charges: ")
        TotalCharges = ask_num("Total Charges: ")

        data = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": SeniorCitizen,
            "Partner": Partner,
            "Dependents": Dependents,
            "tenure": tenure,
            "PhoneService": PhoneService,
            "MultipleLines": MultipleLines,
            "InternetService": InternetService,
            "OnlineSecurity": OnlineSecurity,
            "OnlineBackup": OnlineBackup,
            "DeviceProtection": DeviceProtection,
            "TechSupport": TechSupport,
            "StreamingTV": StreamingTV,
            "StreamingMovies": StreamingMovies,
            "Contract": Contract,
            "PaperlessBilling": PaperlessBilling,
            "PaymentMethod": PaymentMethod,
            "MonthlyCharges": MonthlyCharges,
            "TotalCharges": TotalCharges
        }])

        pred = model.predict(data)[0]
        prob = model.predict_proba(data)[0][1]

        print("\n=== RESULT ===")
        if pred == 1:
            print("⚠️ Customer is LIKELY to CHURN")
            print("Probability:", round(prob, 3))
        else:
            print("✅ Customer is likely to STAY")
            print("Probability:", round(1 - prob, 3))


if __name__ == "__main__":
    main()
