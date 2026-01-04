import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

# 1. LOAD DATA
# ------------------------------------------------------------------
try:
    df = pd.read_csv('student_performance_real_like_names_200.csv')
except:
    # Fallback for your specific path
    df = pd.read_csv(r"C:\Users\mishr\Downloads\student_performance_real_like_names_200.csv")

# 2. FEATURE SELECTION
# ------------------------------------------------------------------
# We explicitly choose the columns you mentioned are important
features = [
    'Weekly_study_time', 
    'Attandance', 
    'commute_time', 
    'grade_term_1',         # Previous CGPA
    'relation_status',
    'failures_term 1&2'
]
target = 'grade_term_2'

X = df[features]
y = df[target]

# 3. DEFINE THE MODEL PIPELINE
# ------------------------------------------------------------------
# We scale the numbers so 'Commute Time' (30 mins) doesn't overpower 'Study Time' (2 hours)
numerical_features = ['Weekly_study_time', 'Attandance', 'commute_time', 'grade_term_1', 'failures_term 1&2']
categorical_features = ['relation_status']

preprocessor = ColumnTransformer(transformers=[
    ('num', StandardScaler(), numerical_features),
    ('cat', OneHotEncoder(drop='first'), categorical_features)
])

# Linear Regression is best for "If X goes up, Y goes down" logic
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])

# 4. TRAIN AND SAVE
# ------------------------------------------------------------------
print("Training model...")
model.fit(X, y)

# Save the trained model
joblib.dump(model, 'my_trained_model.pkl')
print("Model saved as 'my_trained_model.pkl'")

# 5. DIAGNOSTICS (TESTING THE LOGIC)
# ------------------------------------------------------------------
# This prints out exactly how much each factor affects the score
print("\n--- MODEL LOGIC CHECK ---")
coefs = model.named_steps['regressor'].coef_
feature_names = numerical_features + list(model.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out())

for name, weight in zip(feature_names, coefs):
    impact = "Increases Score" if weight > 0 else "Decreases Score"
    print(f"{name}: {weight:.4f} ({impact})")

print("\n(Note: If 'commute_time' is positive, it means your specific data shows longer commutes = higher grades.)")