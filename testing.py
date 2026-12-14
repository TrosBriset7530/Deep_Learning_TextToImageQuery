import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("artifacts/index.csv")
train_idx = df.index[df["split"] == "train"]

_, val_idx = train_test_split(
    train_idx, test_size=0.10, random_state=42, stratify=df.loc[train_idx, "label"]
)
df.loc[val_idx, "split"] = "val"
df.to_csv("artifacts/index.csv", index=False)