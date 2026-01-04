import streamlit as st
import pandas as pd
import joblib

# 1. LOAD MODEL
# ------------------------------------------------------------------
model = joblib.load('my_trained_model.pkl')

# 2. PAGE SETUP
# ------------------------------------------------------------------
st.set_page_config(page_title="Student Grade Predictor", layout="centered")

st.title("🎓 Student Performance Analytics")
st.write("Adjust the factors below to see how they impact the Final Grade.")

# 3. INPUTS (SIDEBAR)
# ------------------------------------------------------------------
st.sidebar.header("Student Profile")

# We use sliders for the factors you want to "test"
study_time = st.sidebar.slider("Weekly Study Hours", 1, 10, 3)
attendance = st.sidebar.slider("Attendance (%)", 0, 100, 85)
commute = st.sidebar.slider("Commute Time (Minutes)", 0, 120, 30)
prev_grade = st.sidebar.slider("Previous Term CGPA (0-10)", 0.0, 10.0, 7.0)
failures = st.sidebar.selectbox("Past Failures", [0, 1, 2, 3])
relation = st.sidebar.radio("Relationship Status", ["Single", "Committed"])

# 4. PREDICTION LOGIC
# ------------------------------------------------------------------
# Create a DataFrame for the model
input_data = pd.DataFrame({
    'Weekly_study_time': [study_time],
    'Attandance': [attendance],
    'commute_time': [commute],
    'grade_term_1': [prev_grade],
    'failures_term 1&2': [failures],
    'relation_status': [relation]
})

# Predict
prediction = model.predict(input_data)[0]
final_score_100 = prediction * 10

# 5. DISPLAY RESULTS
# ------------------------------------------------------------------
col1, col2, col3 = st.columns(3)
col1.metric("Predicted CGPA", f"{prediction:.2f}")
col2.metric("Final Score / 100", f"{final_score_100:.1f}")

# Visual Indicator
if final_score_100 >= 80:
    st.success("🌟 High Performance Expected")
elif final_score_100 >= 60:
    st.info("👍 Average Performance")
else:
    st.error("⚠️ Risk of Low Score")

# 6. "WHAT-IF" ANALYSIS (Testing the Model)
# ------------------------------------------------------------------
st.markdown("---")
st.subheader("📊 What factors are driving this score?")

# Compare strictly to the 'Previous Grade' to show impact of other factors
base_prediction = prev_grade * 10
diff = final_score_100 - base_prediction

if diff > 0:
    st.write(f"This student is performing **{abs(diff):.1f} points better** than their previous term.")
    st.write("Positive drivers: High Attendance or Study Hours.")
elif diff < 0:
    st.write(f"This student is performing **{abs(diff):.1f} points worse** than their previous term.")
    st.write("Negative drivers: Low Attendance, Commute fatigue, or Distractions.")
else:
    st.write("Performance is stable compared to last term.")