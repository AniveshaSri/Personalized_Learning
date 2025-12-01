import pandas as pd

students = pd.read_csv("data/clean/studentsperformance.csv")
hours = pd.read_csv("data/clean/student_study_hours.csv")
online = pd.read_csv("data/clean/online_learning.csv")
courses = pd.read_csv("data/clean/udemy_courses.csv")

print("\n=== Students Columns ===")
print(students.columns)

print("\n=== Study Hours Columns ===")
print(hours.columns)

print("\n=== Online Learning Columns ===")
print(online.columns)

print("\n=== Courses Columns ===")
print(courses.columns)