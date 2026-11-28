
from modules.preprocessing import load_data, clean_data

from modules.quality_rules import (
    calculate_department_metrics,
    generate_quality_alerts
)

df = load_data()
df = clean_data(df)

metrics = calculate_department_metrics(df)

print("\nDEPARTMENT QUALITY METRICS")
print(metrics)

alerts = generate_quality_alerts(metrics)

print("\nQUALITY ALERTS")

if alerts.empty:
    print("No quality concerns detected.")
else:
    print(alerts.to_string(index=False))
