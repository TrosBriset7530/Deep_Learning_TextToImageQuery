"""Evaluasi pencarian teks->citra: bandingkan beberapa cara membentuk kueri.

Mode kueri (semuanya zero-shot, tanpa training):
  name           nama spesies apa adanya, mis. "Southern Dogface"  (baseline, sama dengan eval_text_query.py)
  template       "a photo of a southern dogface butterfly"
  ensemble       rata-rata embedding dari beberapa template
  proto          rata-rata embedding SELURUH caption train milik spesies itu (prototipe caption)
  ensemble+proto gabungan keduanya

Evaluasi dijalankan pada dua split:
  train  citra yang sama dengan pembuat indeks. Untuk mode proto/ensemble+proto angka ini
         BOCOR (caption berasal dari citra yang sedang dievaluasi), jadi tandai sebagai batas atas.
  test   citra yang tidak pernah dipakai membangun prototipe -> ini angka yang jujur.
         Hanya dijalankan kalau kolom label split test di index.csv terisi (bukan "unknown").

Contoh:
  python eval_text_query_v2.py --captions Butterfly_caption_species_v4.csv
  python eval_text_query_v2.py --art artifacts_ft --model ckpt/best      # model hasil fine-tune
"""
import argparse
import csv
import re
from pathlib import Path

import numpy as np

BASE_MODEL = "openai/clip-vit-base-patch32"
K = 5

TEMPLATES = [
    "a photo of a {} butterfly",
    "a close-up photo of a {} butterfly",
    "a {} butterfly resting on a leaf or flower",
    "a photo of the {} butterfly, a species of butterfly",
    "{} butterfly",
]


def format_name(label):
    return str(label).replace("_", " ").strip().title()


def l2norm(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


# --------------------------------------------------------------------------- data
def load_index(art):
    art = Path(art)
    with open(art / "index.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    emb = np.load(art / "image_embeddings.npy")
    assert len(rows) == len(emb), f"index.csv ({len(rows)}) dan image_embeddings.npy ({len(emb)}) tidak sejajar"
    split = np.array([r["split"] for r in rows])
    labels = np.array([r["label"] for r in rows])
    return rows, emb, split, labels


def load_captions(captions_csv, rows):
    """Kembalikan {label: [caption, ...]} dari citra TRAIN saja.

    captions_csv: file lebar (image_name, caption_1..caption_5). Nama file train dan test bisa
    sama (Image_1.jpg), jadi pemetaan nama->label dibatasi ke baris train.
    Kalau None, pakai kolom `caption` di index.csv (satu caption per citra).
    """
    by_label = {}
    train_label = {r["filename"]: r["label"] for r in rows if r["split"] == "train"}
    if captions_csv:
        with open(captions_csv, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                lab = train_label.get(r["image_name"])
                if lab is None:
                    continue
                for c, v in r.items():
                    if c.startswith("caption_") and v and v.strip():
                        by_label.setdefault(lab, []).append(re.sub(r"^\s*\d+\.\s*", "", v).strip())
    else:
        for r in rows:
            if r["split"] == "train" and r.get("caption"):
                by_label.setdefault(r["label"], []).append(r["caption"].strip())
    return by_label


# --------------------------------------------------------------------------- model
def make_text_encoder(model_name, device):
    import torch
    from transformers import CLIPModel, CLIPProcessor

    model = CLIPModel.from_pretrained(model_name).to(device).eval()
    try:
        proc = CLIPProcessor.from_pretrained(model_name)
    except Exception:  # checkpoint tanpa processor -> pakai milik model dasar
        proc = CLIPProcessor.from_pretrained(BASE_MODEL)

    @torch.no_grad()
    def encode(texts, bs=256):
        out = []
        for i in range(0, len(texts), bs):
            t = proc(text=list(texts[i:i + bs]), return_tensors="pt", padding=True,
                     truncation=True, max_length=77).to(device)
            f = model.text_projection(
                model.text_model(input_ids=t["input_ids"], attention_mask=t["attention_mask"]).pooler_output
            )
            out.append((f / f.norm(dim=-1, keepdim=True)).float().cpu().numpy())
        return np.concatenate(out)

    return encode


# --------------------------------------------------------------------------- metrics
def evaluate(sims, pool_labels, species, k=K):
    """sims: (n_pool, n_species). Satu kueri per spesies; metrik sama dengan skrip asli."""
    per = []
    for j, sp in enumerate(species):
        order = np.argsort(-sims[:, j])[:k]
        hits = pool_labels[order] == sp
        per.append({
            "label": sp,
            "top1": int(hits[0]),
            "hits_top5": int(hits.sum()),
            "purity_top5": float(hits.mean()),
            "best_score": float(sims[order[0], j]),
        })
    n = len(per)
    summary = {
        "n_queries": n,
        "top1": sum(p["top1"] for p in per) / n,
        "recall_at_k": sum(p["hits_top5"] > 0 for p in per) / n,
        "purity_at_k": float(np.mean([p["purity_top5"] for p in per])),
    }
    return summary, per


# --------------------------------------------------------------------------- query modes
def build_query_matrices(species, encode, captions_by_label):
    names = [format_name(s) for s in species]
    lower = [n.lower() for n in names]
    modes = {}

    modes["name"] = l2norm(encode(names))
    modes["template"] = l2norm(encode([TEMPLATES[0].format(n) for n in lower]))

    per_tpl = np.stack([l2norm(encode([t.format(n) for n in lower])) for t in TEMPLATES])  # (T, S, D)
    modes["ensemble"] = l2norm(l2norm(per_tpl).mean(axis=0))

    if captions_by_label:
        protos = []
        for s in species:
            caps = captions_by_label.get(s)
            if not caps:
                raise SystemExit(f"tidak ada caption train untuk spesies {s!r}")
            protos.append(l2norm(encode(caps)).mean(axis=0))
            if len(protos) % 10 == 0:
                print(f"  prototipe caption: {len(protos)}/{len(species)}", flush=True)
        modes["proto"] = l2norm(np.stack(protos))
        modes["ensemble+proto"] = l2norm(modes["ensemble"] + modes["proto"])
    return names, modes


def run(emb, split, labels, species, query_modes, k=K):
    """Hitung metrik untuk tiap (mode, split). Mengembalikan (ringkasan, detail)."""
    summaries, details = [], []
    for sp_name in ("train","val","test"):
        mask = split == sp_name
        pool_labels = labels[mask]
        if not mask.any() or set(pool_labels) <= {"unknown", ""}:
            continue
        in_pool = [i for i, s in enumerate(species) if (pool_labels == s).any()]
        sp_used = [species[i] for i in in_pool]
        for mode, Q in query_modes.items():
            sims = emb[mask] @ Q[in_pool].T
            summ, per = evaluate(sims, pool_labels, sp_used, k)
            leaky = sp_name == "train" and mode in ("proto", "ensemble+proto")
            summaries.append({"mode": mode, "split": sp_name, "leaky": int(leaky), **summ})
            details += [{"mode": mode, "split": sp_name, **p} for p in per]
    return summaries, details


def print_table(summaries, k=K):
    print(f"\n{'mode':<16}{'split':<7}{'top-1':>8}{f'R@{k}':>8}{f'pur@{k}':>9}   note")
    for s in summaries:
        note = "BOCOR (caption dari citra yang sama) - batas atas" if s["leaky"] else ""
        print(f"{s['mode']:<16}{s['split']:<7}{s['top1']:>8.4f}{s['recall_at_k']:>8.4f}{s['purity_at_k']:>9.4f}   {note}")


def save_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", default="artifacts", help="folder berisi index.csv + image_embeddings.npy")
    ap.add_argument("--captions", default=None,
                    help="CSV caption lebar (image_name, caption_1..5). Default: kolom caption di index.csv")
    ap.add_argument("--model", default=BASE_MODEL, help="model dasar atau folder checkpoint hasil fine-tune")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--k", type=int, default=K)
    args = ap.parse_args()

    import torch
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    art = Path(args.art)
    rows, emb, split, labels = load_index(art)
    species = sorted(set(labels[split == "train"]))
    captions = load_captions(args.captions, rows)
    print(f"{len(species)} spesies | {int((split == 'train').sum())} train | {int((split == 'test').sum())} test "
          f"| {sum(len(v) for v in captions.values())} caption train")

    encode = make_text_encoder(args.model, device)
    _, modes = build_query_matrices(species, encode, captions)

    summaries, details = run(emb, split, labels, species, modes, args.k)
    print_table(summaries, args.k)
    if not any(s["split"] == "test" for s in summaries):
        print("\n(split test dilewati: label test di index.csv adalah 'unknown')")

    save_csv(art / "text_query_eval_v2_summary.csv", summaries)
    save_csv(art / "text_query_eval_v2_detail.csv", details)
    print(f"\nringkasan -> {art / 'text_query_eval_v2_summary.csv'}\ndetail    -> {art / 'text_query_eval_v2_detail.csv'}")


if __name__ == "__main__":

    main()