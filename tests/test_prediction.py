
from pathlib import Path
import joblib

from modules.preprocessing import (
    load_data,
    clean_data,
    prepare_data
)

from modules.prediction import (
    train_decision_tree,
    train_random_forest,
    evaluate_model
)

df = load_data()
df = clean_data(df)

X_train, X_test, y_train, y_test, preprocessor = prepare_data(df)

print("\nTraining Decision Tree...")
decision_tree = train_decision_tree(X_train, y_train)

print("\nTraining Random Forest...")
random_forest = train_random_forest(X_train, y_train)

decision_results = evaluate_model(
    decision_tree, X_test, y_test
)

forest_results = evaluate_model(
    random_forest, X_test, y_test
)

print("\n========== DECISION TREE RESULTS ==========")

print("Accuracy:", round(decision_results["Accuracy"], 4))
print("Precision:", round(decision_results["Precision"], 4))
print("Recall:", round(decision_results["Recall"], 4))
print("F1 Score:", round(decision_results["F1 Score"], 4))

print("\n========== RANDOM FOREST RESULTS ==========")

print("Accuracy:", round(forest_results["Accuracy"], 4))
print("Precision:", round(forest_results["Precision"], 4))
print("Recall:", round(forest_results["Recall"], 4))
print("F1 Score:", round(forest_results["F1 Score"], 4))

comparison = {
    "Decision Tree": [
        decision_results["Accuracy"],
        decision_results["Precision"],
        decision_results["Recall"],
        decision_results["F1 Score"]
    ],
    "Random Forest": [
        forest_results["Accuracy"],
        forest_results["Precision"],
        forest_results["Recall"],
        forest_results["F1 Score"]
    ]
}

import pandas as pd

comparison_df = pd.DataFrame(
    comparison,
    index=["Accuracy", "Precision", "Recall", "F1 Score"]
)

print("\n========== MODEL COMPARISON ==========")
print(comparison_df.round(4))

model_dir = Path("models")
model_dir.mkdir(exist_ok=True)

joblib.dump(decision_tree, model_dir / "decision_tree.pkl")
joblib.dump(random_forest, model_dir / "random_forest.pkl")
joblib.dump(preprocessor, model_dir / "preprocessor.pkl")

print("\nBoth models and preprocessor saved successfully!")
