import pandas as pd

def generate_recommendations(alerts):
    recommendations = []

    recommendation_map = {
        "Low Department Performance": (
            "Review assessment results and identify topics where students need academic support."
        ),
        "High Academic Risk": (
            "Arrange targeted tutoring and remedial sessions for at-risk students."
        ),
        "Low Student Participation": (
            "Introduce interactive activities, classroom discussions, quizzes and group work."
        )
    }

    for _, row in alerts.iterrows():
        recommendations.append({
            "Department": row["Department"],
            "Concern": row["Alert"],
            "Recommendation": recommendation_map[row["Alert"]]
        })

    return pd.DataFrame(
        recommendations,
        columns=["Department", "Concern", "Recommendation"]
    )