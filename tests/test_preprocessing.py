
from modules.preprocessing import (
    load_data,
    clean_data,
    prepare_data
)

df = load_data()

print("Original Dataset:", df.shape)

df = clean_data(df)

print("Cleaned Dataset:", df.shape)

df.to_csv("data/cleaned_students.csv", index=False)

X_train, X_test, y_train, y_test, preprocessor = prepare_data(df)

print("\nPreprocessing Results")

print("Training Features:", X_train.shape)
print("Testing Features:", X_test.shape)

print("Training Records:", len(y_train))
print("Testing Records:", len(y_test))

print("\nTraining Target Distribution:")
print(y_train.value_counts())

print("\nTesting Target Distribution:")
print(y_test.value_counts())

print("\nPreprocessing completed successfully!")
