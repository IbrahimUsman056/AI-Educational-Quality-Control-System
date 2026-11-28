import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "students.csv"


def load_data():
    df = pd.read_csv(DATA_PATH)
    return df


def clean_data(df):
    df = df.copy()

    df["Parent_Education_Level"] = (
        df["Parent_Education_Level"].fillna("Unknown")
    )

    df = df.drop_duplicates()

    return df


def prepare_data(df):
    df = df.copy()

    df["Academic_Risk"] = df["Grade"].apply(
        lambda grade: 1 if grade in ["D", "F"] else 0
    )

    features = [
        "Attendance (%)",
        "Midterm_Score",
        "Assignments_Avg",
        "Quizzes_Avg",
        "Participation_Score",
        "Projects_Score",
        "Study_Hours_per_Week",
        "Stress_Level (1-10)",
        "Sleep_Hours_per_Night",
        "Age",
        "Department"
    ]

    X = df[features]
    y = df["Academic_Risk"]

    numerical_features = [
        "Attendance (%)",
        "Midterm_Score",
        "Assignments_Avg",
        "Quizzes_Avg",
        "Participation_Score",
        "Projects_Score",
        "Study_Hours_per_Week",
        "Stress_Level (1-10)",
        "Sleep_Hours_per_Night",
        "Age"
    ]

    categorical_features = ["Department"]

    numerical_transformer = SimpleImputer(
        strategy="median"
    )

    categorical_transformer = ColumnTransformer(
        transformers=[
            (
                "department",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            )
        ],
        remainder="passthrough"
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numbers",
                numerical_transformer,
                numerical_features
            ),
            (
                "categories",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            )
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    X_train = preprocessor.fit_transform(X_train)
    X_test = preprocessor.transform(X_test)

    return X_train, X_test, y_train, y_test, preprocessor
