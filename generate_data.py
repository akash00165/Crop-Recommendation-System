"""
generate_data.py
Generates a synthetic Crop Recommendation dataset that closely mirrors
the real Kaggle dataset (N, P, K, temperature, humidity, ph, rainfall → crop).
In your actual project, replace this with the real CSV from:
https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset
"""

import numpy as np
import pandas as pd

np.random.seed(42)

CROP_PROFILES = {
    "rice":        dict(N=(60,120), P=(30,60),  K=(30,60),  temp=(20,30), hum=(75,95), ph=(5.5,7.0), rain=(150,300)),
    "maize":       dict(N=(60,110), P=(35,70),  K=(15,50),  temp=(18,30), hum=(55,80), ph=(5.5,7.5), rain=(55,130)),
    "chickpea":    dict(N=(10,45),  P=(55,100), K=(60,110), temp=(15,25), hum=(15,55), ph=(6.0,8.0), rain=(25,75)),
    "kidneybeans": dict(N=(10,45),  P=(55,100), K=(15,35),  temp=(15,25), hum=(15,55), ph=(5.5,7.0), rain=(25,75)),
    "pigeonpeas":  dict(N=(10,45),  P=(55,100), K=(15,30),  temp=(20,35), hum=(30,60), ph=(5.5,7.5), rain=(25,100)),
    "mothbeans":   dict(N=(10,45),  P=(35,70),  K=(15,30),  temp=(24,38), hum=(25,55), ph=(6.0,8.0), rain=(25,60)),
    "mungbean":    dict(N=(10,45),  P=(35,70),  K=(10,30),  temp=(22,35), hum=(80,95), ph=(6.0,7.5), rain=(25,75)),
    "blackgram":   dict(N=(10,45),  P=(55,100), K=(15,30),  temp=(22,35), hum=(60,85), ph=(6.0,7.5), rain=(50,100)),
    "lentil":      dict(N=(10,45),  P=(55,100), K=(15,30),  temp=(12,22), hum=(60,85), ph=(6.0,8.0), rain=(25,60)),
    "pomegranate": dict(N=(10,25),  P=(10,35),  K=(25,60),  temp=(20,38), hum=(70,95), ph=(6.5,8.5), rain=(100,200)),
    "banana":      dict(N=(70,115), P=(55,100), K=(40,75),  temp=(22,35), hum=(75,90), ph=(5.5,7.0), rain=(100,300)),
    "mango":       dict(N=(10,25),  P=(10,25),  K=(25,50),  temp=(25,40), hum=(45,65), ph=(5.0,7.0), rain=(90,200)),
    "grapes":      dict(N=(10,25),  P=(100,150),K=(195,210),temp=(8,40),  hum=(80,95), ph=(5.5,6.5), rain=(55,70)),
    "watermelon":  dict(N=(80,120), P=(10,30),  K=(40,60),  temp=(24,38), hum=(80,95), ph=(6.0,7.0), rain=(50,100)),
    "muskmelon":   dict(N=(80,120), P=(10,30),  K=(40,60),  temp=(25,38), hum=(90,95), ph=(6.0,7.5), rain=(20,30)),
    "apple":       dict(N=(0,20),   P=(100,150),K=(195,210),temp=(8,22),  hum=(90,95), ph=(5.5,7.0), rain=(100,200)),
    "orange":      dict(N=(0,20),   P=(10,25),  K=(5,25),   temp=(10,25), hum=(90,95), ph=(6.0,7.5), rain=(100,200)),
    "papaya":      dict(N=(40,65),  P=(55,100), K=(40,75),  temp=(25,38), hum=(90,95), ph=(6.5,7.5), rain=(100,200)),
    "coconut":     dict(N=(10,25),  P=(10,35),  K=(25,45),  temp=(25,38), hum=(75,95), ph=(5.5,7.0), rain=(150,300)),
    "cotton":      dict(N=(90,140), P=(35,70),  K=(15,35),  temp=(24,38), hum=(55,85), ph=(6.0,8.0), rain=(60,130)),
    "jute":        dict(N=(60,100), P=(35,70),  K=(35,70),  temp=(24,38), hum=(60,90), ph=(6.0,8.0), rain=(150,250)),
    "coffee":      dict(N=(80,120), P=(10,35),  K=(15,35),  temp=(15,28), hum=(55,90), ph=(6.0,6.5), rain=(150,250)),
}

records = []
samples_per_crop = 100

for crop, ranges in CROP_PROFILES.items():
    for _ in range(samples_per_crop):
        records.append({
            "N":           round(np.random.uniform(*ranges["N"]), 1),
            "P":           round(np.random.uniform(*ranges["P"]), 1),
            "K":           round(np.random.uniform(*ranges["K"]), 1),
            "temperature": round(np.random.uniform(*ranges["temp"]), 2),
            "humidity":    round(np.random.uniform(*ranges["hum"]), 2),
            "ph":          round(np.random.uniform(*ranges["ph"]), 2),
            "rainfall":    round(np.random.uniform(*ranges["rain"]), 2),
            "label":       crop,
        })

df = pd.DataFrame(records).sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv("/home/claude/crop_recommendation/data/crop_data.csv", index=False)
print(f"Dataset saved: {len(df)} rows, {df['label'].nunique()} crops")
print(df['label'].value_counts().to_string())
