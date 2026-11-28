
import pandas as pd

def calculate_department_metrics(df):
    df = df.copy()

    df["Academic_Risk"] = df["Grade"].apply(
        lambda grade: 1 if grade in ["D", "F"] else 0
    )

    department_metrics = df.groupby("Department").agg(
        Average_Score=("Total_Score", "mean"),
        Risk_Percentage=("Academic_Risk", "mean"),
        Average_Attendance=("Attendance (%)", "mean"),
        Average_Participation=("Participation_Score", "mean")
    )

    department_metrics["Risk_Percentage"] *= 100

    return department_metrics.round(2)


def generate_quality_alerts(department_metrics):
    alerts = []

    for department, row in department_metrics.iterrows():

        if row["Average_Score"] < 70:
            alerts.append({
                "Department": department,
                "Alert": "Low Department Performance",
                "Details": f"Average score is {row['Average_Score']}"
            })

        if row["Risk_Percentage"] > 40:
            alerts.append({
                "Department": department,
                "Alert": "High Academic Risk",
                "Details": f"At-risk students: {row['Risk_Percentage']}%"
            })

        if row["Average_Participation"] < 50:
            alerts.append({
                "Department": department,
                "Alert": "Low Student Participation",
                "Details": f"Average participation: {row['Average_Participation']}"
            })

    return pd.DataFrame(
        alerts,
        columns=["Department", "Alert", "Details"]
    )
