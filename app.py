
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

from modules.preprocessing import clean_data
from modules.analysis import (
    get_grade_distribution,
    get_department_distribution,
    get_average_scores,
    get_department_performance,
    get_risk_distribution,
    get_attendance_performance,
    get_study_hours_performance
)
from modules.quality_rules import (
    calculate_department_metrics,
    generate_quality_alerts
)
from modules.recommendations import generate_recommendations
from modules.prediction import predict_student_risk


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "students.csv"


st.set_page_config(
    page_title="AI Educational Quality Control System",
    page_icon="🎓",
    layout="wide"
)


@st.cache_data
def load_student_data():
    df = pd.read_csv(DATA_PATH)
    df = clean_data(df)
    return df


@st.cache_resource
def load_models():
    decision_tree = joblib.load(
        BASE_DIR / "models" / "decision_tree.pkl"
    )

    random_forest = joblib.load(
        BASE_DIR / "models" / "random_forest.pkl"
    )

    preprocessor = joblib.load(
        BASE_DIR / "models" / "preprocessor.pkl"
    )

    return decision_tree, random_forest, preprocessor


df = load_student_data()


st.sidebar.title("AI Educational QC")
st.sidebar.write("Academic Quality Monitoring System")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Exploratory Data Analysis",
        "AI Risk Prediction",
        "Quality Monitoring"
    ]
)


# --------------------------------------------------
# PAGE 1: OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.title("AI-Based Educational Quality Control System")

    st.write(
        "A data-driven system for analyzing student performance, "
        "identifying academic risk, and monitoring department-level "
        "educational quality."
    )

    st.divider()

    total_students = len(df)
    total_departments = df["Department"].nunique()
    average_score = df["Total_Score"].mean()
    at_risk_students = df["Grade"].isin(["D", "F"]).sum()
    risk_percentage = (at_risk_students / total_students) * 100

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Students", total_students)
    col2.metric("Departments", total_departments)
    col3.metric("Average Score", f"{average_score:.2f}")
    col4.metric("At-Risk Students", f"{risk_percentage:.2f}%")

    st.divider()

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Dataset Information")

    col1, col2 = st.columns(2)

    with col1:
        st.write("**Dataset Shape**")
        st.write(f"Rows: {df.shape[0]}")
        st.write(f"Columns: {df.shape[1]}")

        st.write("**Numerical Columns**")
        st.write(df.select_dtypes(include="number").columns.tolist())

    with col2:
        st.write("**Categorical Columns**")
        st.write(df.select_dtypes(include="object").columns.tolist())

        st.write("**Missing Values After Cleaning**")
        st.write(int(df.isnull().sum().sum()))

        st.write("**Duplicate Records**")
        st.write(int(df.duplicated().sum()))

    st.subheader("Statistical Summary")
    st.dataframe(df.describe(), use_container_width=True)


# --------------------------------------------------
# PAGE 2: EXPLORATORY DATA ANALYSIS
# --------------------------------------------------

elif page == "Exploratory Data Analysis":

    st.title("Exploratory Data Analysis")

    st.write(
        "Explore student grades, department performance, "
        "assessment scores, and academic risk."
    )

    st.divider()

    st.subheader("Grade Distribution")

    grade_distribution = get_grade_distribution(df)
    st.bar_chart(grade_distribution)

    st.subheader("Department Distribution")

    department_distribution = get_department_distribution(df)
    st.bar_chart(department_distribution)

    st.divider()

    st.subheader("Average Assessment Scores")

    average_scores = get_average_scores(df)
    st.bar_chart(average_scores)

    st.subheader("Department Performance")

    department_performance = get_department_performance(df)
    st.dataframe(
        department_performance,
        use_container_width=True
    )

    st.bar_chart(department_performance["Total_Score"])

    st.divider()

    st.subheader("Academic Risk Distribution")

    risk_distribution = get_risk_distribution(df)
    st.bar_chart(risk_distribution)

    risk_df = df.copy()
    risk_df["Academic_Risk"] = risk_df["Grade"].apply(
        lambda grade: 1 if grade in ["D", "F"] else 0
    )

    st.subheader("Attendance by Academic Risk Group")

    attendance_performance = get_attendance_performance(risk_df)
    st.bar_chart(attendance_performance)

    st.subheader("Study Hours by Academic Risk Group")

    study_hours_performance = get_study_hours_performance(risk_df)
    st.bar_chart(study_hours_performance)

    st.divider()

    st.subheader("Overall Academic Performance")

    st.metric(
        "Average Total Score",
        f"{df['Total_Score'].mean():.2f}"
    )


# --------------------------------------------------
# PAGE 3: AI RISK PREDICTION
# --------------------------------------------------

elif page == "AI Risk Prediction":

    st.title("AI-Based Academic Risk Prediction")

    st.write(
        "Enter a student's academic information to predict "
        "their academic risk using a trained machine learning model."
    )

    st.info(
        "This prediction is an early-warning indicator and should "
        "not replace human academic assessment."
    )

    decision_tree, random_forest, preprocessor = load_models()

    with st.form("prediction_form"):

        st.subheader("Student Academic Information")

        col1, col2 = st.columns(2)

        with col1:

            attendance = st.number_input(
                "Attendance (%)",
                min_value=0.0,
                max_value=100.0,
                value=75.0
            )

            midterm = st.number_input(
                "Midterm Score",
                min_value=0.0,
                max_value=100.0,
                value=70.0
            )

            assignments = st.number_input(
                "Assignments Average",
                min_value=0.0,
                max_value=100.0,
                value=75.0
            )

            quizzes = st.number_input(
                "Quizzes Average",
                min_value=0.0,
                max_value=100.0,
                value=75.0
            )

            participation = st.number_input(
                "Participation Score",
                min_value=0.0,
                max_value=100.0,
                value=50.0
            )

            projects = st.number_input(
                "Projects Score",
                min_value=0.0,
                max_value=100.0,
                value=75.0
            )

        with col2:

            study_hours = st.number_input(
                "Study Hours per Week",
                min_value=0.0,
                max_value=100.0,
                value=17.0
            )

            stress = st.number_input(
                "Stress Level (1-10)",
                min_value=1,
                max_value=10,
                value=5
            )

            sleep = st.number_input(
                "Sleep Hours per Night",
                min_value=0.0,
                max_value=24.0,
                value=7.0
            )

            age = st.number_input(
                "Age",
                min_value=15,
                max_value=60,
                value=20
            )

            department = st.selectbox(
                "Department",
                [
                    "Business",
                    "CS",
                    "Engineering",
                    "Mathematics"
                ]
            )

        model_choice = st.selectbox(
            "Select AI Model",
            [
                "Decision Tree",
                "Random Forest"
            ]
        )

        submitted = st.form_submit_button(
            "Predict Academic Risk"
        )

    if submitted:

        student_data = {
            "Attendance (%)": attendance,
            "Midterm_Score": midterm,
            "Assignments_Avg": assignments,
            "Quizzes_Avg": quizzes,
            "Participation_Score": participation,
            "Projects_Score": projects,
            "Study_Hours_per_Week": study_hours,
            "Stress_Level (1-10)": stress,
            "Sleep_Hours_per_Night": sleep,
            "Age": age,
            "Department": department
        }

        selected_model = (
            decision_tree
            if model_choice == "Decision Tree"
            else random_forest
        )

        result = predict_student_risk(
            selected_model,
            preprocessor,
            student_data
        )

        st.divider()

        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        with col1:

            if result["Prediction"] == "At Risk":

                st.error("Student is predicted to be At Risk")

            else:

                st.success("Student is predicted to be Not At Risk")

        with col2:

            st.metric(
                "At-Risk Probability",
                f"{result['Risk Probability']}%"
            )

        st.caption(
            f"Model used: {model_choice}"
        )

        st.progress(
            result["Risk Probability"] / 100
        )

        st.warning(
            "The probability is a model estimate based on learned "
            "patterns in the dataset, not a guarantee of future performance."
        )


# --------------------------------------------------
# PAGE 4: QUALITY MONITORING
# --------------------------------------------------

elif page == "Quality Monitoring":

    st.title("Department-Level Quality Monitoring")

    st.write(
        "Monitor department performance, academic risk, "
        "student attendance, and participation."
    )

    st.divider()

    department_metrics = calculate_department_metrics(df)

    st.subheader("Department Quality Metrics")

    st.dataframe(
        department_metrics,
        use_container_width=True
    )

    st.divider()

    st.subheader("Department Average Scores")

    st.bar_chart(department_metrics["Average_Score"])

    st.subheader("Department Academic Risk Percentage")

    st.bar_chart(department_metrics["Risk_Percentage"])

    st.subheader("Department Student Participation")

    st.bar_chart(department_metrics["Average_Participation"])

    st.divider()

    alerts = generate_quality_alerts(department_metrics)

    st.subheader("Quality Alerts")

    if alerts.empty:

        st.success("No quality alerts detected.")

    else:

        st.dataframe(
            alerts,
            use_container_width=True,
            hide_index=True
        )

        for _, row in alerts.iterrows():

            st.warning(
                f"**{row['Department']} — {row['Alert']}**\n\n"
                f"{row['Details']}"
            )

    st.divider()

    st.subheader("Department Recommendations")

    recommendations = generate_recommendations(alerts)

    if recommendations.empty:

        st.success(
            "No recommendations required. "
            "All departments meet the defined quality rules."
        )

    else:

        st.dataframe(
            recommendations,
            use_container_width=True,
            hide_index=True
        )


