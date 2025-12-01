import pandas as pd
import os

RAW_PATH = "../data/raw/"
PROCESSED_PATH = "../data/processed/"

os.makedirs(RAW_PATH, exist_ok=True)
os.makedirs(PROCESSED_PATH, exist_ok=True)

# -----------------------------
# LOAD DATASETS
# -----------------------------

def load_student_performance():
    return pd.read_csv(RAW_PATH + "students_performance.csv")

def load_coursera_courses():
    return pd.read_csv(RAW_PATH + "coursera_courses.csv")

def load_udemy_courses():
    return pd.read_csv(RAW_PATH + "udemy_courses.csv")

def load_nptel_courses():
    return pd.read_csv(RAW_PATH + "nptel_courses.csv")

def load_learning_styles():
    return pd.read_csv(RAW_PATH + "learning_styles.csv")

# -----------------------------
# CLEANING
# -----------------------------

def clean_courses(df):
    df = df.dropna(subset=["course_title"])
    df["course_title"] = df["course_title"].str.strip()
    return df[["course_title", "subject", "level", "rating"]]

def clean_students(df):
    df["avg_score"] = df[["math score", "reading score", "writing score"]].mean(axis=1)
    return df[["gender", "race/ethnicity", "avg_score", "parental level of education"]]

# -----------------------------
# MERGE RESOURCES
# -----------------------------

def merge_all_resources(coursera, udemy, nptel):
    merged = pd.concat([coursera, udemy, nptel], ignore_index=True)
    merged = merged.drop_duplicates(subset="course_title")
    return merged

# -----------------------------
# SAVE CLEAN DATA
# -----------------------------

def save(df, name):
    df.to_parquet(PROCESSED_PATH + name + ".parquet")

def main():
    print("Loading data...")
    s = load_student_performance()
    c = load_coursera_courses()
    u = load_udemy_courses()
    n = load_nptel_courses()

    print("Cleaning data...")
    s_clean = clean_students(s)
    c_clean = clean_courses(c)
    u_clean = clean_courses(u)
    n_clean = clean_courses(n)

    print("Merging resources...")
    merged_resources = merge_all_resources(c_clean, u_clean, n_clean)

    print("Saving files...")
    save(s_clean, "clean_students")
    save(merged_resources, "learning_resources")

    print("Done. 🎉 Clean datasets saved inside /data/processed/")

if __name__ == "__main__":
    main()
