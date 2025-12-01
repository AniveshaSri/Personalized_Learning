import pandas as pd
import numpy as np
import os

np.random.seed(42)

styles = ["Visual", "Auditory", "Reading/Writing", "Kinesthetic"]

data = {
    "student_id": range(1, 501),
    "learning_style": np.random.choice(styles, 500),
    "confidence": np.random.uniform(0.5, 1.0, 500)
}

df = pd.DataFrame(data)

os.makedirs("data/raw", exist_ok=True)
df.to_csv("data/raw/learning_styles.csv", index=False)

print("✔ Synthetic learning style data generated!")
