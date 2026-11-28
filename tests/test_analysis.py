
from modules.preprocessing import load_data, clean_data
from modules.analysis import (
    get_grade_distribution,
    get_department_distribution,
    get_average_scores,
    get_department_performance,
    get_risk_distribution,
    get_attendance_performance,
    get_study_hours_performance
)

df = load_data()
df = clean_data(df)

print("\nGRADE DISTRIBUTION")
print(get_grade_distribution(df))

print("\nDEPARTMENT DISTRIBUTION")
print(get_department_distribution(df))

print("\nAVERAGE SCORES")
print(get_average_scores(df))

print("\nDEPARTMENT PERFORMANCE")
print(get_department_performance(df))

print("\nACADEMIC RISK DISTRIBUTION")
print(get_risk_distribution(df))

df["Academic_Risk"] = df["Grade"].apply(
    lambda grade: 1 if grade in ["D", "F"] else 0
)

print("\nATTENDANCE BY RISK GROUP")
print(get_attendance_performance(df))

print("\nSTUDY HOURS BY RISK GROUP")
print(get_study_hours_performance(df))
