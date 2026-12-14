import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("artifacts/index.csv")
emb = np.load("artifacts/image_embeddings.npy")

train_mask = (df["split"] == "train").to_numpy()
test_mask = (df["split"] == "test").to_numpy()

clf = LogisticRegression(max_iter=1000, C=10.0, random_state=42)
clf.fit(emb[train_mask], df.loc[train_mask, "label"])
df.loc[test_mask, "label"] = clf.predict(emb[test_mask])

df.to_csv("artifacts/index.csv", index=False)
with open("artifacts/species_clf.pkl", "wb") as f:
    pickle.dump(clf, f)