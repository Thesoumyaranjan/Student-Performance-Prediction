import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt

model = joblib.load("models/student_performance_model.pkl")

if "history" not in st.session_state:
    st.session_state.history = []

# -----------------------------
# Value Mappings
# -----------------------------

gender_map = {
    "Male": 0,
    "Female": 1
}

ethnicity_map = {
    "White": 0,
    "Black": 1,
    "Asian": 2,
    "Other": 3
}

parent_education_map = {
    "None": 0,
    "High School": 1,
    "Bachelor's": 2,
    "Master's": 3,
    "PhD": 4
}

yes_no_map = {
    "No": 0,
    "Yes": 1
}

parent_support_map = {
    "Very Low": 0,
    "Low": 1,
    "Moderate": 2,
    "High": 3,
    "Very High": 4
}

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="centered"
)

# ==========================
# Sidebar
# ==========================

st.sidebar.title("🎓 Project Information")
st.sidebar.markdown("""
### Student Performance Prediction

This application predicts a student's GPA using a Linear Regression model.

### Machine Learning Model

✅ Linear Regression

### Model Performance

📈 R² Score : **0.9568**

📉 RMSE : **0.1889**

### Technologies Used

- Python
- Pandas
- Scikit-learn
- Streamlit
""")
st.sidebar.markdown("---")
st.sidebar.subheader("Dataset")
st.sidebar.write("📊 Total Records : 2392")
st.sidebar.write("🎯 Target : GPA")
st.sidebar.write("📈 Features : 12")
st.sidebar.markdown("---")
st.sidebar.subheader("👨‍💻 Developer")
st.sidebar.write("Soumya Ranjan Behera")
st.sidebar.write("Data Science & AI Internship Project")

st.title("🎓 Student Performance Prediction System")

st.markdown("""
Welcome to the **Student Performance Prediction System**.

This application uses a **Linear Regression Machine Learning model** to predict a student's GPA based on academic performance, attendance, parental support, and extracurricular activities.

👉 Fill in the student's information below and click **Predict GPA** to view the results.
""")

st.header("👤 Personal Information")
age = st.slider("Age", 15, 18, 16)

gender = st.selectbox(
    "Gender",
    list(gender_map.keys())
)
gender = gender_map[gender]

st.divider()
st.header("📚 Academic Information")

ethnicity = st.selectbox(
    "Ethnicity",
    list(ethnicity_map.keys())
)
ethnicity = ethnicity_map[ethnicity]

parent_education = st.selectbox(
    "Parental Education",
    list(parent_education_map.keys())
)
parent_education = parent_education_map[parent_education]

study_time = st.slider(
    "Study Time Weekly",
    0.0,
    20.0,
    10.0
)

absences = st.slider(
    "Absences",
    0,
    30,
    5
)

tutoring = st.selectbox(
    "Tutoring",
    list(yes_no_map.keys())
)
tutoring = yes_no_map[tutoring]

parent_support = st.selectbox(
    "Parental Support",
    list(parent_support_map.keys())
)
parent_support = parent_support_map[parent_support]     

st.divider()
st.header("🏆 Student Activities")

extracurricular = st.selectbox(
    "Extracurricular",
    list(yes_no_map.keys())
)
extracurricular = yes_no_map[extracurricular]

sports = st.selectbox(
    "Sports",
    list(yes_no_map.keys())
)
sports = yes_no_map[sports]

music = st.selectbox(
    "Music",
    list(yes_no_map.keys())
)
music = yes_no_map[music]

volunteering = st.selectbox(
    "Volunteering",
    list(yes_no_map.keys())
)
volunteering = yes_no_map[volunteering]             

if st.button("🎯 Predict GPA", use_container_width=True)        :

    input_data = pd.DataFrame([{
        "Age": age,
        "Gender": gender,
        "Ethnicity": ethnicity,
        "ParentalEducation": parent_education,
        "StudyTimeWeekly": study_time,
        "Absences": absences,
        "Tutoring": tutoring,
        "ParentalSupport": parent_support,
        "Extracurricular": extracurricular,
        "Sports": sports,
        "Music": music,
        "Volunteering": volunteering
    }])

    prediction = model.predict(input_data)
    predicted_gpa = float(prediction[0])

    st.session_state.history.append({
        "Predicted GPA": round(predicted_gpa, 2),
        "Study Time": study_time,
        "Absences": absences
    })

    st.markdown("---")
    st.subheader("📊 Prediction Dashboard")
    st.metric(
        label="Predicted GPA",
        value=f"{predicted_gpa:.2f}"
    )

    # GPA Progress Bar
    st.progress(min(predicted_gpa / 4.0, 1.0))
    st.caption(f"{predicted_gpa:.2f} / 4.00 GPA")

    # Performance Score
    st.markdown("### 📈 Performance Score")
    st.metric(
        label="Overall Performance",
        value=f"{(predicted_gpa/4)*100:.1f}%"
    )

    if predicted_gpa >= 3.5:
        st.success("🌟 Excellent Performance")

    elif predicted_gpa >= 3.0:
        st.info("👍 Good Performance")

    elif predicted_gpa >= 2.0:
        st.warning("⚠️ Average Performance")

    else:
        st.error("❌ Needs Improvement")

    st.markdown("---")
    st.subheader("💡 AI Recommendations")

    if study_time < 8:
        st.write("📚 Increase weekly study time.")

    if absences > 10:
        st.write("📅 Reduce absences to improve performance.")

    if tutoring == 0:
        st.write("👨‍🏫 Consider joining tutoring sessions.")

    if sports == 0:
        st.write("🏃 Participate in sports for better overall development.")

    if volunteering == 0:
        st.write("🤝 Engage in volunteering activities.")
    
    st.markdown("---")
    st.subheader("📋 Student Summary")
    summary = pd.DataFrame({
        "Field": [
            "Age",
            "Gender",
            "Study Time (hrs/week)",
            "Absences",
            "Tutoring",
            "Parental Support",
            "Sports",
            "Music"
        ],
        "Value": [
            age,
            "Male" if gender == 0 else "Female",
            study_time,
            absences,
            "Yes" if tutoring == 1 else "No",
            parent_support,
            "Yes" if sports == 1 else "No",
            "Yes" if music == 1 else "No"
        ]
    })
    st.table(summary)

    st.markdown("---")
    st.subheader("📈 Model Information")
    model_info = pd.DataFrame({
        "Metric": [
            "Algorithm",
            "R² Score",
            "RMSE",
            "MAE"
        ],
        "Value": [
            "Linear Regression",
            "0.9568",
            "0.1889",
            "0.1506"
        ]
    })
    st.table(model_info)

    st.markdown("---")
    st.subheader("📊 GPA Visualization")

    fig, ax = plt.subplots(figsize=(5, 1.5))
    ax.barh(
        ["Predicted GPA"],
        [predicted_gpa],
    )

    ax.set_xlim(0, 4)
    ax.set_xlabel("GPA")
    st.pyplot(fig)

    st.markdown("---")
    st.subheader("📥 Download Prediction Report")

    report = pd.DataFrame({
        "Predicted GPA": [round(predicted_gpa, 2)],
        "Performance": [
            "Excellent" if predicted_gpa >= 3.5 else
            "Good" if predicted_gpa >= 3.0 else
            "Average" if predicted_gpa >= 2.0 else
            "Needs Improvement"
        ],
        "Study Time": [study_time],
        "Absences": [absences],
        "Tutoring": ["Yes" if tutoring == 1 else "No"]
    })

    csv = report.to_csv(index=False)

    st.download_button(
        label="📥 Download CSV Report",
        data=csv,
        file_name="student_prediction_report.csv",
        mime="text/csv"
    )

    st.markdown("---")
    st.subheader("📖 About This Project")
    st.write("""
    This project was developed as part of a Data Science & AI Internship.

    The application predicts a student's GPA using a trained Linear Regression model.

    ### Features

    - Student GPA Prediction
    - Interactive Dashboard
    - AI-Based Recommendations
    - Student Summary
    - Prediction Report Download
    - Machine Learning Performance Metrics

    ### Technologies Used

    - Python
    - Pandas
    - NumPy
    - Scikit-Learn
    - Streamlit
    - Matplotlib
    """)
     
    if st.session_state.history:

        st.markdown("---")
        st.subheader("📜 Prediction History")
        history_df = pd.DataFrame(st.session_state.history)
        st.dataframe(history_df, use_container_width=True)

    st.markdown("---")
    st.caption(
        "🎓 Student Performance Prediction | Built with Python, Scikit-Learn and Streamlit"
    )
