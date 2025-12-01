import pandas as pd
import numpy as np
import random
import os

# Output path (change if needed)
OUTPUT_PATH = r"D:\AI_Driven_Student_Learning_Pathways\backend\data\raw"

# Ensure folder exists
os.makedirs(OUTPUT_PATH, exist_ok=True)

# ----------------------------
# 1️⃣ STUDENT PERFORMANCE DATA
# ----------------------------

n = 400

genders = ["male", "female"]
ethnic_groups = ["group A", "group B", "group C", "group D", "group E"]
parent_edu = [
    "high school", "some college", "associate", "bachelor's", "master's"
]
lunch_types = ["standard", "free/reduced"]
test_prep = ["none", "completed"]

students_performance = pd.DataFrame({
    "gender": np.random.choice(genders, n),
    "race/ethnicity": np.random.choice(ethnic_groups, n),
    "parental_education": np.random.choice(parent_edu, n),
    "lunch": np.random.choice(lunch_types, n),
    "test_prep": np.random.choice(test_prep, n),
    "math": np.random.randint(0, 101, n),
    "reading": np.random.randint(0, 101, n),
    "writing": np.random.randint(0, 101, n),
})

students_performance.to_csv(
    f"{OUTPUT_PATH}/studentsperformance.csv", index=False
)

# ----------------------------
# 2️⃣ STUDY HOURS DATA
# ----------------------------

study_hours = pd.DataFrame({
    "student_id": np.arange(1, n+1),
    "study_hours": np.round(np.random.uniform(0, 10, n), 2),
    "score": np.random.randint(0, 101, n)
})

study_hours.to_csv(
    f"{OUTPUT_PATH}/student_study_hours.csv", index=False
)

# ----------------------------
# 3️⃣ ONLINE LEARNING DATA
# ----------------------------

platforms = ["Coursera", "Udemy", "edX", "Khan Academy", "Skillshare"]

online_learning = pd.DataFrame({
    "student_id": np.random.randint(1, n+1, n),
    "platform": np.random.choice(platforms, n),
    "time_spent_minutes": np.random.randint(10, 600, n),
    "course_completed": np.random.choice(["Yes", "No"], n)
})

online_learning.to_csv(
    f"{OUTPUT_PATH}/online_learning.csv", index=False
)

# ----------------------------
# 4️⃣ UDEMY COURSES DATA
# ----------------------------

course_names = [
    "Python for Beginners", "ML A-Z", "Deep Learning Bootcamp",
    "Data Science with R", "Excel Complete Guide",
    "Web Dev Bootcamp", "AI with Python", "NLP Masterclass"
]

levels = ["Beginner", "Intermediate", "Advanced"]

udemy_courses = pd.DataFrame({
    "course_id": np.arange(1, n+1),
    "course_name": np.random.choice(course_names, n),
    "level": np.random.choice(levels, n),
    "rating": np.round(np.random.uniform(3.5, 5.0, n), 2),
    "price": np.random.randint(399, 4999, n)
})

udemy_courses.to_csv(
    f"{OUTPUT_PATH}/udemy_courses.csv", index=False
)

print("\n🎉 All 4 datasets generated successfully with 400 rows each!")
print(f"Saved in: {OUTPUT_PATH}")