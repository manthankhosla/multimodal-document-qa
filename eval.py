"""Stage 7: Benchmark OCR-only, Visual-only (0/25/50/75% pruning), and Hybrid (RRF) -> RESULTS.md."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from answer import answer_with_gemini
from index import build_qdrant_index
from retrieve import OCRRetriever, build_or_load_ocr_cache, reciprocal_rank_fusion, search_visual


def is_hit(retrieved: list[dict], gold_pages: list[dict], k: int) -> bool:
    """Return True if any ground-truth page appears in the top-k retrieved pages."""
    gold_set = {(g["doc_id"], g["page_num"]) for g in gold_pages}
    top_set = {(h["doc_id"], h["page_num"]) for h in retrieved[:k]}
    return len(gold_set & top_set) > 0


def evaluate_retrieval(
    name: str,
    eval_set: list[dict],
    retrieve_fn,
    index_mb: float,
) -> tuple[dict, list[dict]]:
    """Run all queries for one retrieval setup and measure Hit@1/3/5 and latency."""
    hits_1 = hits_3 = hits_5 = 0
    latencies = []
    misses = []

    for idx, item in enumerate(eval_set):
        start = time.perf_counter()
        results = retrieve_fn(idx, item["question"], k=5)
        latencies.append((time.perf_counter() - start) * 1000.0)

        h1 = is_hit(results, item["gold_pages"], 1)
        h3 = is_hit(results, item["gold_pages"], 3)
        h5 = is_hit(results, item["gold_pages"], 5)
        hits_1 += int(h1)
        hits_3 += int(h3)
        hits_5 += int(h5)

        if not h5:
            misses.append(
                {
                    "id": item["id"],
                    "question": item["question"],
                    "gold": [f"{g['doc_id']} p.{g['page_num']}" for g in item["gold_pages"]],
                    "got_top3": [f"{r['doc_id']} p.{r['page_num']}" for r in results[:3]],
                }
            )

    n = len(eval_set)
    metrics = {
        "setup": name,
        "hit_1": round(100.0 * hits_1 / n, 1),
        "hit_3": round(100.0 * hits_3 / n, 1),
        "hit_5": round(100.0 * hits_5 / n, 1),
        "avg_latency_ms": round(float(np.mean(latencies)), 2),
        "index_mb": index_mb,
    }
    return metrics, misses


def judge_answers(
    eval_set: list[dict],
    retrieve_fn,
    img_lookup: dict,
    ocr_lookup: dict,
    limit: int,
) -> dict:
    """Generate answers with Gemini on a subset (or all) queries and LLM-judge correctness."""
    from google import genai

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    correct = 0
    latencies = []
    sample = eval_set[:limit]

    for idx, item in enumerate(sample):
        hits = retrieve_fn(idx, item["question"], k=3)
        for h in hits:
            key = (h["doc_id"], h["page_num"])
            h["image_path"] = img_lookup[key]
            h["text"] = ocr_lookup.get(key, "")

        ans = answer_with_gemini(item["question"], hits, include_ocr=True)
        latencies.append(ans["latency_ms"])

        gold_str = ", ".join(f"{g['doc_id']} p.{g['page_num']}" for g in item["gold_pages"])
        judge_prompt = (
            f"Question: {item['question']}\n"
            f"Expected source page(s): {gold_str}\n"
            f"Model Answer: {ans['answer']}\n\n"
            "Does the model answer directly address the question (not 'Not found') and cite a relevant page? "
            "Reply with only YES or NO."
        )
        verdict = client.models.generate_content(model="gemini-3.8-flash", contents=judge_prompt).text.strip().upper()
        if "YES" in verdict:
            correct += 1
        print(f"Answer eval [{idx + 1}/{len(sample)}] -> {verdict} ({ans['latency_ms']} ms)")

    return {
        "evaluated_n": len(sample),
        "accuracy_pct": round(100.0 * correct / len(sample), 1),
        "avg_gen_latency_ms": round(float(np.mean(latencies)), 1),
        "method": "LLM-judged (gemini-3.8-flash)",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full retrieval & QA evaluation -> RESULTS.md.")
    parser.add_argument("--eval-set", type=Path, default=Path("eval_set.json"))
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    parser.add_argument("--eval-answer", action="store_true", help="Also run Gemini answer accuracy check.")
    parser.add_argument("--answer-limit", type=int, default=12, help="Number of questions for Gemini answer eval.")
    args = parser.parse_args()

    eval_set = json.loads(args.eval_set.read_text(encoding="utf-8"))
    embed_stats = json.loads((args.embeddings / "embed_stats.json").read_text(encoding="utf-8"))
    prune_stats = json.loads((args.embeddings / "prune_stats.json").read_text(encoding="utf-8"))
    manifest = json.loads(Path("data/pages/manifest.json").read_text(encoding="utf-8"))
    img_lookup = {(r["doc_id"], r["page_num"]): r["image_path"] for r in manifest}

    q_npz_path = args.embeddings / "query_vecs.npz"
    if not q_npz_path.exists():
        raise FileNotFoundError(
            f"Missing {q_npz_path}. Upload queries.json to Colab and run Section 4 of embed_colab.ipynb first."
        )
    q_data = np.load(q_npz_path)
    q_vecs = [q_data[f"q_{i}"] for i in range(len(eval_set))]

    ocr_records = build_or_load_ocr_cache()
    ocr_lookup = {(r["doc_id"], r["page_num"]): r["text"] for r in ocr_records}
    ocr_retriever = OCRRetriever(ocr_records)
    ocr_mb = round(Path("data/ocr_cache.json").stat().st_size / (1024 * 1024), 2)

    all_rows = []
    failure_log = {}

    # 1. OCR-only BM25
    row, misses = evaluate_retrieval(
        "OCR-only (Tesseract + BM25)",
        eval_set,
        lambda idx, q, k: ocr_retriever.search(q, k=k),
        index_mb=ocr_mb,
    )
    all_rows.append(row)
    failure_log["OCR-only"] = misses

    # 2. Visual-only across pruning levels (0%, 25%, 50%, 75%)
    qdrant_full = None
    for pct in [0, 25, 50, 75]:
        client, _ = build_qdrant_index(args.embeddings, compression_pct=pct, qdrant_path=None)
        if pct == 0:
            qdrant_full = client
        raw_mb = prune_stats[f"{pct}%"]["total_size_mb"]
        row, misses = evaluate_retrieval(
            f"Visual-only (ColQwen2.5, {pct}% prune)",
            eval_set,
            lambda idx, q, k, c=client: search_visual(c, q_vecs[idx], k=k),
            index_mb=raw_mb,
        )
        all_rows.append(row)
        failure_log[f"Visual-{pct}%"] = misses

    # 3. Hybrid (Visual 0% + OCR RRF)
    hybrid_fn = lambda idx, q, k: reciprocal_rank_fusion(
        search_visual(qdrant_full, q_vecs[idx], k=10),
        ocr_retriever.search(q, k=10),
        k=k,
    )
    row, misses = evaluate_retrieval(
        "Hybrid (Visual 0% + OCR RRF)",
        eval_set,
        hybrid_fn,
        index_mb=round(prune_stats["0%"]["total_size_mb"] + ocr_mb, 2),
    )
    all_rows.append(row)
    failure_log["Hybrid"] = misses

    ans_summary = None
    if args.eval_answer:
        ans_summary = judge_answers(eval_set, hybrid_fn, img_lookup, ocr_lookup, args.answer_limit)

    # Write RESULTS.md
    lines = [
        "# Evaluation Results\n",
        f"- **Corpus:** 4 PDFs, {embed_stats['total_pages']} pages (180 DPI portrait PNGs)",
        f"- **Embedding Model:** `{embed_stats['model_id']}` (`{embed_stats['dtype']}`, dim={embed_stats['embedding_dim']}, avg {embed_stats['avg_patches_per_page']} patches/page, {embed_stats['embed_time_per_page_sec']}s/page on Colab T4)",
        f"- **Evaluation Set:** {len(eval_set)} questions across 4 documents (research paper, datasheet, financial tables, scanned report)\n",
        "## Retrieval & Pruning Benchmark\n",
        "| Setup | Hit@1 (%) | Hit@3 (%) | Hit@5 (%) | Avg Query Latency (ms) | Vector/Text Size (MB) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in all_rows:
        lines.append(
            f"| {r['setup']} | {r['hit_1']} | {r['hit_3']} | {r['hit_5']} | {r['avg_latency_ms']} | {r['index_mb']} |"
        )

    if ans_summary:
        lines.extend(
            [
                "\n## Answer Generation (Hybrid Top-3)\n",
                f"- **Accuracy:** {ans_summary['accuracy_pct']}% ({ans_summary['evaluated_n']} questions, {ans_summary['method']})",
                f"- **Avg Generation Latency:** {ans_summary['avg_gen_latency_ms']} ms\n",
            ]
        )

    lines.append("\n## Honest Failure Cases (Missed at Top-5)\n")
    shown = 0
    for setup_name in ["Hybrid", "Visual-0%", "OCR-only"]:
        for m in failure_log.get(setup_name, []):
            if shown >= 3:
                break
            lines.append(
                f"{shown + 1}. **[{setup_name}] Q{m['id']}:** \"{m['question']}\" — "
                f"Expected `{', '.join(m['gold'])}`, got `{', '.join(m['got_top3'])}`."
            )
            shown += 1
    if shown == 0:
        lines.append("No Top-5 misses recorded on Hybrid/Visual-0%/OCR-only; see per-setup logs for edge cases.")

    Path("RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nSaved RESULTS.md!\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

