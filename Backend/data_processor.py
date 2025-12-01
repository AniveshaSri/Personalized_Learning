import os
import pandas as pd

DATA_DIR = "../data/raw"

def load_data():
    datasets = {}
    
    for file in os.listdir(DATA_DIR):
        if file.endswith(".csv"):
            path = os.path.join(DATA_DIR, file)
            print(f"Loading {file}...")
            datasets[file] = pd.read_csv(path)

    print("\n✔ All datasets loaded.")
    return datasets

def clean_data(df):
    df = df.copy()
    df = df.dropna()
    
    # Normalize numeric columns
    num_cols = df.select_dtypes(include="number").columns
    df[num_cols] = (df[num_cols] - df[num_cols].mean()) / df[num_cols].std()
    
    return df

def save_clean(df, name):
    CLEAN_DIR = "../data/clean"
    os.makedirs(CLEAN_DIR, exist_ok=True)

    path = os.path.join(CLEAN_DIR, name)
    df.to_csv(path, index=False)
    print(f"Saved cleaned data: {path}")


if __name__ == "__main__":
    datasets = load_data()

    for name, df in datasets.items():
        cleaned = clean_data(df)
        save_clean(cleaned, name)
    
    print("\n🎉 Data processing complete!")