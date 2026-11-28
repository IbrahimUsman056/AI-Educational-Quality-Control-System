from modules.preprocessing import load_data, clean_data
from modules.quality_rules import calculate_department_metrics, generate_quality_alerts
from modules.recommendations import generate_recommendations

df = load_data()
df = clean_data(df)

department_metrics = calculate_department_metrics(df)
alerts = generate_quality_alerts(department_metrics)

recommendations = generate_recommendations(alerts)

print("\nQUALITY ALERTS")
print(alerts.to_string(index=False))

print("\nDEPARTMENT RECOMMENDATIONS")
print(recommendations.to_string(index=False))