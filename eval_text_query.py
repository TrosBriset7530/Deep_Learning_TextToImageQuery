"""Evaluasi kuantitatif pencarian teks->citra pada split train.

Kueri = nama spesies. Embedding citra sudah ada di artifacts/, jadi skrip ini
hanya menghitung embedding teks lalu mengukur akurasi top-1, Recall@5, dan
kemurnian (purity) top-5. Catatan penting: evaluasi dilakukan pada citra train
(kumpulan yang sama dengan yang dipakai membangun indeks), jadi angkanya adalah
batas atas, bukan akurasi generalisasi.
"""
import csv
from pathlib import Path

import numpy as np

ART = Path("artifacts")
MODEL_NAME = "openai/clip-vit-base-patch32"
K = 5


def format_name(label):
    return str(label).replace("_", " ").strip().title()


def main():
    import torch
    from transformers import CLIPModel, CLIPProcessor

    rows = list(csv.DictReader(open(ART / "index.csv", encoding="utf-8")))
    emb = np.load(ART / "image_embeddings.npy")
    train_mask = np.array([r["split"] == "train" for r in rows])
    labels = np.array([r["label"] for r in rows])

    species = sorted(set(labels[train_mask]))
    queries = [format_name(s) for s in species]

    model = CLIPModel.from_pretrained(MODEL_NAME).eval()
    proc = CLIPProcessor.from_pretrained(MODEL_NAME)
    with torch.no_grad():
        t = proc(text=queries, return_tensors="pt", padding=True, truncation=True, max_length=77)
        q = model.text_projection(
            model.text_model(input_ids=t["input_ids"], attention_mask=t["attention_mask"]).pooler_output
        )
        q = (q / q.norm(dim=-1, keepdim=True)).numpy()

    sims = emb[train_mask] @ q.T          # (n_train, n_species)
    labels_train = labels[train_mask]

    top1 = 0
    recall5 = 0
    purity = []
    out_rows = []
    for j, (sp, text) in enumerate(zip(species, queries)):
        order = np.argsort(-sims[:, j])[:K]
        hits = labels_train[order] == sp
        top1 += bool(hits[0])
        recall5 += bool(hits.any())
        purity.append(hits.mean())
        out_rows.append({"query": text, "label": sp, "top1": int(hits[0]),
                         "hits_top5": int(hits.sum()), "purity_top5": round(float(hits.mean()), 4),
                         "best_score": round(float(sims[order[0], j]), 4)})

    n = len(species)
    print(f"spesies (kueri)      : {n}")
    print(f"citra train dievaluasi: {int(train_mask.sum())}")
    print(f"top-1 accuracy        : {top1 / n:.4f} ({top1}/{n})")
    print(f"Recall@{K}             : {recall5 / n:.4f} ({recall5}/{n})")
    print(f"purity@{K}             : {np.mean(purity):.4f}")

    with open(ART / "text_query_eval.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"detail per kueri -> {ART / 'text_query_eval.csv'}")


if __name__ == "__main__":
    main()