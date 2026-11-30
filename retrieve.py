"""Stage 4: Visual (Qdrant MaxSim), OCR-BM25, and Hybrid (RRF) retrieval."""

import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image
from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi

from index import COLLECTION_NAME


def tokenize(text: str) -> list[str]:
    """Simple alphanumeric lowercase tokenizer for BM25."""
    return re.findall(r"\w+", text.lower())


def build_or_load_ocr_cache(
    manifest_path: Path = Path("data/pages/manifest.json"),
    cache_path: Path = Path("data/ocr_cache.json"),
) -> list[dict]:
    """Run Tesseract OCR on all rendered pages once and cache to JSON."""
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    import pytesseract

    # Check common Windows install location if tesseract is not on PATH.
    win_default = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    if win_default.exists():
        pytesseract.pytesseract.tesseract_cmd = str(win_default)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ocr_records = []
    start = time.perf_counter()

    for idx, rec in enumerate(manifest):
        img = Image.open(rec["image_path"]).convert("RGB")
        text = pytesseract.image_to_string(img)
        ocr_records.append(
            {
                "doc_id": rec["doc_id"],
                "page_num": rec["page_num"],
                "image_path": rec["image_path"],
                "text": text,
            }
        )
        if (idx + 1) % 20 == 0:
            print(f"OCR progress: {idx + 1}/{len(manifest)} pages")

    elapsed = time.perf_counter() - start
    cache_path.write_text(json.dumps(ocr_records, indent=2), encoding="utf-8")
    print(f"OCR complete: {len(ocr_records)} pages in {elapsed:.2f}s -> {cache_path}")
    return ocr_records


class OCRRetriever:
    """BM25 retriever over Tesseract-extracted page text."""

    def __init__(self, ocr_records: list[dict]) -> None:
        self.records = ocr_records
        corpus = [tokenize(r["text"]) for r in ocr_records]
        self.bm25 = BM25Okapi(corpus)

    def search(self, query: str, k: int = 5) -> list[dict]:
        scores = self.bm25.get_scores(tokenize(query))
        top_idx = np.argsort(scores)[::-1][:k]
        return [
            {
                "doc_id": self.records[i]["doc_id"],
                "page_num": self.records[i]["page_num"],
                "score": float(scores[i]),
                "text": self.records[i]["text"],
            }
            for i in top_idx
        ]


def search_visual(
    client: QdrantClient,
    query_vecs: np.ndarray,
    k: int = 5,
    collection_name: str = COLLECTION_NAME,
) -> list[dict]:
    """Query Qdrant multi-vector index using MaxSim late interaction."""
    q_clean = np.nan_to_num(query_vecs.astype(np.float32), nan=0.0)
    res = client.query_points(
        collection_name=collection_name,
        query=q_clean.tolist(),
        using="patches",
        limit=k,
    )
    return [
        {
            "doc_id": pt.payload["doc_id"],
            "page_num": pt.payload["page_num"],
            "score": float(pt.score),
            "grid_h": pt.payload["grid_h"],
            "grid_w": pt.payload["grid_w"],
            "vec_file": pt.payload["vec_file"],
        }
        for pt in res.points
    ]


def reciprocal_rank_fusion(
    visual_hits: list[dict], ocr_hits: list[dict], k: int = 5, rrf_k: int = 60
) -> list[dict]:
    """Fuse visual and OCR rankings via Reciprocal Rank Fusion (RRF)."""
    fused: dict[tuple[str, int], dict] = {}

    for rank, hit in enumerate(visual_hits, start=1):
        key = (hit["doc_id"], hit["page_num"])
        fused[key] = {**hit, "rrf_score": 1.0 / (rrf_k + rank)}

    for rank, hit in enumerate(ocr_hits, start=1):
        key = (hit["doc_id"], hit["page_num"])
        if key not in fused:
            fused[key] = {"doc_id": hit["doc_id"], "page_num": hit["page_num"], "rrf_score": 0.0}
        fused[key]["rrf_score"] += 1.0 / (rrf_k + rank)

    ranked = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)
    for item in ranked:
        item["score"] = item["rrf_score"]
    return ranked[:k]


def compute_patch_heatmap(query_vecs: np.ndarray, doc_vecs: np.ndarray) -> np.ndarray:
    """Compute per-patch MaxSim importance: max cosine similarity over all query tokens."""
    q = np.nan_to_num(query_vecs.astype(np.float32), nan=0.0)
    d = np.nan_to_num(doc_vecs.astype(np.float32), nan=0.0)

    q_norm = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-8)
    d_norm = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-8)

    # Similarity matrix: (num_query_tokens, num_patches) -> max over query tokens
    sim_matrix = q_norm @ d_norm.T
    return np.max(sim_matrix, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build OCR cache and test BM25 retrieval.")
    parser.add_argument("--query", type=str, default="Raspberry Pi Pico GPIO pinout")
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()

    ocr_records = build_or_load_ocr_cache()
    ocr = OCRRetriever(ocr_records)
    hits = ocr.search(args.query, k=args.k)
    print(f"\nTop-{args.k} OCR+BM25 hits for: '{args.query}'")
    for h in hits:
        print(f"  score={h['score']:.3f}  {h['doc_id']} p.{h['page_num']}")


if __name__ == "__main__":
    main()

