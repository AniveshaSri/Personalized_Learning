import pandas as pd
import os

RAW_DIR = "data/raw"
CLEAN_DIR = "data/clean"

os.makedirs(CLEAN_DIR, exist_ok=True)

datasets = {
    "students": "studentsperformance.csv",
    "hours": "student_study_hours.csv",
    "online": "online_learning.csv",
    "udemy": "udemy_courses.csv",
    "styles": "learning_styles.csv"
}

for name, file in datasets.items():
    raw_path = os.path.join(RAW_DIR, file)
    clean_path = os.path.join(CLEAN_DIR, file)

    if os.path.exists(raw_path):
        print(f"Cleaning: {file}")
        df = pd.read_csv(raw_path)
        df = df.dropna()  # remove missing rows
        df.to_csv(clean_path, index=False)
    else:
        print(f"❌ Missing: {file}")

print("\n🎉 All available datasets cleaned & saved to /data/clean")
