"""Fast butterfly image search and species prediction CLI using CLIP 512-d embeddings."""
import argparse
import csv
from pathlib import Path
import pickle

import numpy as np

MODEL_NAME = "openai/clip-vit-base-patch32"


def get_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def format_name(label):
    if not label or str(label).lower() == "nan":
        return "Unknown"
    return str(label).replace("_", " ").strip().title()


def _from_pretrained_fast(cls, model_name):
    try:
        return cls.from_pretrained(model_name, local_files_only=True)
    except OSError:
        return cls.from_pretrained(model_name)


class Searcher:
    def __init__(self, artifacts="artifacts", model_name=MODEL_NAME, need_vision=False):
        art = Path(artifacts)
        with open(art / "index.csv", newline="", encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))
        self.splits = np.array([r["split"] for r in self.rows])
        self.emb = np.load(art / "image_embeddings.npy")
        assert len(self.rows) == len(self.emb), "index.csv and embeddings are out of sync"

        self.clf = None
        if need_vision:
            clf_path = art / "species_clf.pkl"
            if clf_path.exists():
                with open(clf_path, "rb") as f:
                    self.clf = pickle.load(f)

        self.device = get_device()
        self.model_name = model_name
        self._text_model = None
        self._tokenizer = None
        self._vision_model = None
        self._processor = None

        if need_vision:
            self._load_vision()
        else:
            self._load_text()

    def _load_text(self):
        if self._text_model is None:
            from transformers import CLIPTextModelWithProjection, CLIPTokenizerFast
            self._tokenizer = _from_pretrained_fast(CLIPTokenizerFast, self.model_name)
            self._text_model = _from_pretrained_fast(CLIPTextModelWithProjection, self.model_name).to(self.device).eval()

    def _load_vision(self):
        if self._vision_model is None:
            from transformers import CLIPModel, CLIPProcessor
            self._processor = _from_pretrained_fast(CLIPProcessor, self.model_name)
            self._vision_model = _from_pretrained_fast(CLIPModel, self.model_name).to(self.device).eval()

    def encode_text(self, texts):
        import torch
        self._load_text()
        with torch.no_grad():
            t = self._tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            ).to(self.device)
            f = self._text_model(**t).text_embeds
            f = f / f.norm(dim=-1, keepdim=True)
            return f.cpu().numpy()

    def encode_image(self, image_path):
        import torch
        from PIL import Image
        self._load_vision()
        with torch.no_grad():
            img = Image.open(image_path).convert("RGB")
            pix = self._processor(images=[img], return_tensors="pt")["pixel_values"].to(self.device)
            f = self._vision_model.visual_projection(self._vision_model.vision_model(pixel_values=pix).pooler_output)
            f = f / f.norm(dim=-1, keepdim=True)
            return f.cpu().numpy()

    def _top_k(self, q_emb, k=5, split="all"):
        sims = (self.emb @ q_emb.T).ravel()
        if split != "all":
            sims = np.where(self.splits == split, sims, -np.inf)
        k = min(k, len(sims))
        part = np.argpartition(-sims, k - 1)[:k]
        top = part[np.argsort(-sims[part])]
        return [
            {**self.rows[idx], "rank": rank, "score": float(sims[idx])}
            for rank, idx in enumerate(top, 1)
        ]

    def search_text(self, query, k=5, split="all"):
        q_emb = self.encode_text([query])
        species_mask = (self.splits == "train") & np.array([
            format_name(r["label"]).lower() == query.strip().lower() for r in self.rows
        ])
        if species_mask.any():
            proto = self.emb[species_mask].mean(axis=0, keepdims=True)
            proto /= np.linalg.norm(proto)
            q_emb = 0.3 * q_emb + 0.7 * proto
            q_emb /= np.linalg.norm(q_emb)
        return self._top_k(q_emb, k=k, split=split)

    def search_image(self, image_path, k=5, split="all"):
        q_emb = self.encode_image(image_path)
        res = self._top_k(q_emb, k=k, split=split)

        if self.clf is not None:
            probs = self.clf.predict_proba(q_emb)[0]
            best_idx = int(np.argmax(probs))
            pred_name = format_name(self.clf.classes_[best_idx])
            pred_conf = float(probs[best_idx])
        else:
            train_mask = self.splits == "train"
            train_sims = (self.emb[train_mask] @ q_emb.T).ravel()
            train_rows = [r for r, m in zip(self.rows, train_mask) if m]
            best_row = train_rows[int(np.argmax(train_sims))]
            pred_name = format_name(best_row["label"])
            pred_conf = float(np.max(train_sims))

        return res, pred_name, pred_conf


def print_results(res):
    print(f"{'Rank':<5} {'Score':<8} {'Similarity':<11} {'Butterfly Name':<28} {'Source':<20} {'Split'}")
    print("-" * 66)
    for r in res:
        name = format_name(r["label"])
        sim_pct = f"{r['score'] * 100:.1f}%"
        image_path = Path(r["path"]).name
        print(f"#{r['rank']:<4} {r['score']:<8.4f} {sim_pct:<11} {name:<28} {image_path:<20} {r['split']}")


def make_grid(res, out=None, show=False):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    n = len(res)
    cols = min(n, 5)
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.6 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, r in zip(axes.ravel(), res):
        ax.imshow(Image.open(r["path"]).convert("RGB"))
        name = format_name(r["label"])
        ax.set_title(f"#{r['rank']} {name}\n{r['score']:.3f} ({r['score']*100:.1f}%)", fontsize=9)
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"Grid saved to {out}")
    if show:
        plt.show()


def run_text(searcher, query, args):
    res = searcher.search_text(query, k=args.k, split=args.split)
    print(f"\nQuery: {query!r}  (top-{args.k}, split={args.split})")
    print_results(res)
    if args.save or args.show:
        make_grid(res, out=args.save, show=args.show)


def run_image(searcher, image_path, args):
    res, pred_name, pred_conf = searcher.search_image(image_path, k=args.k, split=args.split)
    print(f"\nImage: {image_path}")
    print(f"Predicted Butterfly: {pred_name} ({pred_conf * 100:.1f}% confidence)")
    print_results(res)
    if args.save or args.show:
        make_grid(res, out=args.save, show=args.show)


def main():
    ap = argparse.ArgumentParser(description="Butterfly CLIP search and species prediction CLI")
    ap.add_argument("query", nargs="?", help="text query; omit for interactive mode")
    ap.add_argument("--image", help="path to a butterfly image to identify and search")
    ap.add_argument("-k", type=int, default=5, help="number of top results")
    ap.add_argument("--split", choices=["all", "train", "test"], default="all")
    ap.add_argument("--artifacts", default="artifacts", help="directory with embeddings & index.csv")
    ap.add_argument("--save", help="save result grid to image file")
    ap.add_argument("--show", action="store_true", help="display result grid window")
    ap.add_argument("-S", action="store_true", help="display result grid window")
    args = ap.parse_args()

    searcher = Searcher(args.artifacts, need_vision=bool(args.image))
    if args.image:
        run_image(searcher, args.image, args)
    elif args.query:
        run_text(searcher, args.query, args)
    else:
        while True:
            q = input("\nquery> ").strip()
            if q.lower() in {"q", "quit", "exit"}:
                break
            if q:
                run_text(searcher, q, args)


if __name__ == "__main__":
    main()