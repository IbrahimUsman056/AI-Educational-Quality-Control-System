import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

def train_decision_tree(X_train, y_train):
    model = DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    )

    model.fit(X_train, y_train)

    return model


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)

    results = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions),
        "Recall": recall_score(y_test, predictions),
        "F1 Score": f1_score(y_test, predictions),
        "Confusion Matrix": confusion_matrix(y_test, predictions),
        "Classification Report": classification_report(
            y_test,
            predictions,
            target_names=["Not At Risk", "At Risk"]
        )
    }

    return results


from sklearn.ensemble import RandomForestClassifier

def train_random_forest(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=42
    )

    model.fit(X_train, y_train)

    return model

def predict_student_risk(model, preprocessor, student_data):
    student_df = pd.DataFrame([student_data])

    processed_data = preprocessor.transform(student_df)

    prediction = model.predict(processed_data)[0]

    probability = model.predict_proba(processed_data)[0][1]

    result = {
        "Prediction": "At Risk" if prediction == 1 else "Not At Risk",
        "Risk Probability": round(probability * 100, 2)
    }

    return result