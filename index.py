"""Stage 3: Index multi-vector page embeddings in Qdrant with MaxSim scoring."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models


COLLECTION_NAME = "doc_pages"


def dir_size_mb(path: Path) -> float:
    """Compute total disk size of a directory in MB."""
    if not path.exists():
        return 0.0
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total / (1024 * 1024), 2)


def build_qdrant_index(
    embeddings_dir: Path,
    compression_pct: int = 0,
    qdrant_path: str | None = "qdrant_db",
    collection_name: str = COLLECTION_NAME,
) -> tuple[QdrantClient, dict]:
    """Load page patch vectors into Qdrant with a MaxSim multi-vector field."""
    meta_path = embeddings_dir / "pages_meta.json"
    pages_meta = json.loads(meta_path.read_text(encoding="utf-8"))

    # Use local persistent Qdrant (no Docker needed) or ':memory:' if qdrant_path is None.
    client = QdrantClient(path=qdrant_path) if qdrant_path else QdrantClient(":memory:")

    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)

    # Multi-vector field: each point stores a (num_patches, 128) matrix scored via MaxSim.
    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "patches": models.VectorParams(
                size=128,
                distance=models.Distance.COSINE,
                multivector_config=models.MultiVectorConfig(
                    comparator=models.MultiVectorComparator.MAX_SIM
                ),
            )
        },
    )

    vec_root = (
        embeddings_dir / f"pruned_{compression_pct}" / "page_vecs"
        if compression_pct > 0
        else embeddings_dir / "page_vecs"
    )

    start = time.perf_counter()
    points = []
    for idx, rec in enumerate(pages_meta):
        vec_file = vec_root / Path(rec["vec_file"]).name
        vecs = np.nan_to_num(np.load(vec_file).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        points.append(
            models.PointStruct(
                id=idx,
                vector={"patches": vecs.tolist()},
                payload={
                    "doc_id": rec["doc_id"],
                    "page_num": rec["page_num"],
                    "num_patches": int(vecs.shape[0]),
                    "grid_h": rec["grid_h"],
                    "grid_w": rec["grid_w"],
                    "vec_file": str(vec_file),
                },
            )
        )

    # Upsert in chunks to keep memory smooth.
    chunk_size = 20
    for i in range(0, len(points), chunk_size):
        client.upsert(collection_name=collection_name, points=points[i : i + chunk_size])

    index_time = time.perf_counter() - start

    # Measure single-query MaxSim latency with a normalized 12-token probe vector.
    rng = np.random.default_rng(42)
    probe_q = rng.standard_normal((12, 128)).astype(np.float32)
    probe_q /= np.linalg.norm(probe_q, axis=1, keepdims=True) + 1e-8

    q_start = time.perf_counter()
    client.query_points(
        collection_name=collection_name,
        query=probe_q.tolist(),
        using="patches",
        limit=5,
    )
    query_latency_ms = (time.perf_counter() - q_start) * 1000.0

    stats = {
        "compression_pct": compression_pct,
        "pages_indexed": len(points),
        "indexing_time_sec": round(index_time, 3),
        "probe_query_latency_ms": round(query_latency_ms, 2),
        "qdrant_disk_mb": dir_size_mb(Path(qdrant_path)) if qdrant_path else None,
    }
    return client, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Index page patch embeddings into Qdrant.")
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    parser.add_argument("--compression", type=int, default=0, help="0, 25, 50, or 75.")
    parser.add_argument("--qdrant-path", type=str, default="qdrant_db", help="Local DB dir or 'memory'.")
    args = parser.parse_args()

    db_path = None if args.qdrant_path == "memory" else args.qdrant_path
    _, stats = build_qdrant_index(args.embeddings, args.compression, qdrant_path=db_path)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

