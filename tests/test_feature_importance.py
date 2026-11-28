
import pandas as pd

from modules.preprocessing import (
    load_data,
    clean_data,
    prepare_data
)

from modules.prediction import train_decision_tree

df = load_data()
df = clean_data(df)

X_train, X_test, y_train, y_test, preprocessor = prepare_data(df)

model = train_decision_tree(X_train, y_train)

feature_names = preprocessor.get_feature_names_out()

importance = model.feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE")
print(importance_df.to_string(index=False))
