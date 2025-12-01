import os

DATA_DIR = "./data/raw"
os.makedirs(DATA_DIR, exist_ok=True)

# ### DATASETS WE WILL USE ###
DATASETS = {
    "student-performance": "uciml/student-performance",
    "study-hours": "sagnik1511/student-study-hours",
    "online-learning": "evangower/online-learning",
    "course-data": "imoore/udemy-online-education-courses",
    "learning-styles": "alihussainia/learning-style-dataset"
}

print("=== DOWNLOADING FROM KAGGLE ===\n")

for name, dataset in DATASETS.items():
    print(f"Downloading {name} .. from kaggle://{dataset}")
    os.system(f"kaggle datasets download -d {dataset} -p {DATA_DIR} --unzip")
    print(f"✔ Done: {name}\n")

print("\n🎉 ALL DATA DOWNLOADED SUCCESSFULLY!\n")