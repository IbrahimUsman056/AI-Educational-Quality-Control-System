
import pandas as pd

def get_grade_distribution(df):
    return df["Grade"].value_counts().sort_index()

def get_department_distribution(df):
    return df["Department"].value_counts()

def get_average_scores(df):
    columns = [
        "Midterm_Score",
        "Final_Score",
        "Assignments_Avg",
        "Quizzes_Avg",
        "Participation_Score",
        "Projects_Score"
    ]
    return df[columns].mean().round(2)

def get_department_performance(df):
    return df.groupby("Department")[
        ["Midterm_Score", "Final_Score", "Total_Score"]
    ].mean().round(2)

def get_risk_distribution(df):
    df = df.copy()

    df["Academic_Risk"] = df["Grade"].apply(
        lambda grade: 1 if grade in ["D", "F"] else 0
    )

    return df["Academic_Risk"].value_counts().rename(
        index={0: "Not At Risk", 1: "At Risk"}
    )

def get_attendance_performance(df):
    return df.groupby("Academic_Risk")[
        "Attendance (%)"
    ].mean().round(2)

def get_study_hours_performance(df):
    return df.groupby("Academic_Risk")[
        "Study_Hours_per_Week"
    ].mean().round(2)
