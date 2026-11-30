"""Stage 4a: Variance-based patch pruning (25%, 50%, 75% compression).

Note: This is simple variance-based patch pruning (keeping patches with the
highest feature variance across the 128 embedding dimensions), not DocPruner.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def prune_patches(vecs: np.ndarray, compression: float) -> tuple[np.ndarray, np.ndarray]:
    """Keep the highest-variance patches for a given compression ratio (e.g. 0.50 drops 50%)."""
    if compression <= 0.0:
        indices = np.arange(len(vecs))
        return vecs, indices

    keep_ratio = max(0.01, 1.0 - compression)
    keep_n = max(1, int(round(len(vecs) * keep_ratio)))

    # Variance across the 128-dim embedding vector measures patch information spread.
    variances = np.var(np.nan_to_num(vecs.astype(np.float32), nan=0.0), axis=1)
    top_idx = np.argsort(variances)[-keep_n:]
    top_idx_sorted = np.sort(top_idx)  # Preserve spatial patch order
    return vecs[top_idx_sorted], top_idx_sorted


def run_pruning(embeddings_dir: Path, compressions: list[float]) -> dict:
    """Create pruned embedding sets and measure exact size & patch count changes."""
    meta_path = embeddings_dir / "pages_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing {meta_path}. Extract embeddings.zip first.")

    pages_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    summary = {}

    for comp in compressions:
        pct = int(round(comp * 100))
        out_dir = embeddings_dir / f"pruned_{pct}" / "page_vecs"
        out_dir.mkdir(parents=True, exist_ok=True)

        patch_counts = []
        total_bytes = 0

        for rec in pages_meta:
            vecs = np.load(embeddings_dir / rec["vec_file"])
            pruned, _ = prune_patches(vecs, comp)
            out_file = out_dir / Path(rec["vec_file"]).name
            np.save(out_file, pruned)
            patch_counts.append(int(pruned.shape[0]))
            total_bytes += out_file.stat().st_size

        summary[f"{pct}%"] = {
            "compression_pct": pct,
            "avg_patches_per_page": round(float(np.mean(patch_counts)), 1),
            "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        }
        print(
            f"Pruning {pct:2d}% -> avg {summary[f'{pct}%']['avg_patches_per_page']:5.1f} patches/page, "
            f"size = {summary[f'{pct}%']['total_size_mb']:5.2f} MB"
        )

    stats_path = embeddings_dir / "prune_stats.json"
    stats_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run variance-based patch pruning.")
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    parser.add_argument(
        "--levels",
        type=float,
        nargs="+",
        default=[0.0, 0.25, 0.50, 0.75],
        help="Compression ratios to generate (e.g. 0.0 0.25 0.50 0.75).",
    )
    args = parser.parse_args()
    run_pruning(args.embeddings, args.levels)


if __name__ == "__main__":
    main()

