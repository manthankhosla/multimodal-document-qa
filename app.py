"""Stage 6: Streamlit Evidence View with patch-level MaxSim heatmap overlay."""

import json
import os
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw

from answer import answer_with_gemini
from index import build_qdrant_index
from prune import prune_patches
from retrieve import (
    OCRRetriever,
    build_or_load_ocr_cache,
    compute_patch_heatmap,
    reciprocal_rank_fusion,
    search_visual,
)


st.set_page_config(page_title="Multimodal Document QA", layout="wide")
st.title("Vision-First Multimodal Document QA (ColQwen2.5 + Qdrant MaxSim)")


@st.cache_resource
def load_resources(compression_pct: int):
    """Cache Qdrant index, OCR BM25 retriever, and page metadata."""
    emb_dir = Path("embeddings")
    manifest = json.loads(Path("data/pages/manifest.json").read_text(encoding="utf-8"))
    img_lookup = {(r["doc_id"], r["page_num"]): r["image_path"] for r in manifest}

    ocr_records = build_or_load_ocr_cache()
    ocr_lookup = {(r["doc_id"], r["page_num"]): r["text"] for r in ocr_records}
    ocr_retriever = OCRRetriever(ocr_records)

    # Use in-memory Qdrant in Streamlit so switching pruning levels is instant.
    qdrant_client, idx_stats = build_qdrant_index(
        emb_dir, compression_pct=compression_pct, qdrant_path=None
    )

    q_vecs = {}
    q_npz = emb_dir / "query_vecs.npz"
    if q_npz.exists():
        data = np.load(q_npz)
        q_vecs = {k: data[k] for k in data.files}

    eval_queries = []
    if Path("eval_set.json").exists():
        eval_queries = json.loads(Path("eval_set.json").read_text(encoding="utf-8"))

    return img_lookup, ocr_lookup, ocr_retriever, qdrant_client, idx_stats, q_vecs, eval_queries


def overlay_patch_heatmap(
    image: Image.Image,
    query_vecs: np.ndarray,
    doc_vecs_full: np.ndarray,
    grid_h: int,
    grid_w: int,
    top_pct: float = 0.08,
) -> Image.Image:
    """Overlay patch-level MaxSim similarity heatmap + top-patch boxes onto the page."""
    scores = compute_patch_heatmap(query_vecs, doc_vecs_full)
    if len(scores) != grid_h * grid_w:
        return image

    # Normalize scores to [0, 1] for heatmap alpha/color.
    s_min, s_max = float(scores.min()), float(scores.max())
    norm = (scores - s_min) / (s_max - s_min + 1e-8)
    grid = norm.reshape(grid_h, grid_w)

    # Build RGBA red-orange heatmap upsampled to page size.
    heat_rgba = np.zeros((grid_h, grid_w, 4), dtype=np.uint8)
    heat_rgba[..., 0] = 255
    heat_rgba[..., 1] = (255 * (1.0 - grid)).astype(np.uint8)
    heat_rgba[..., 3] = (140 * (grid ** 1.5)).astype(np.uint8)

    heat_img = Image.fromarray(heat_rgba, mode="RGBA").resize(image.size, Image.BILINEAR)
    blended = Image.alpha_composite(image.convert("RGBA"), heat_img)

    # Draw crisp boxes around the top-scoring patches so evidence regions stand out.
    draw = ImageDraw.Draw(blended)
    cell_w = image.width / grid_w
    cell_h = image.height / grid_h
    thresh = np.quantile(norm, 1.0 - top_pct)
    for r in range(grid_h):
        for c in range(grid_w):
            if grid[r, c] >= thresh:
                x0, y0 = int(c * cell_w), int(r * cell_h)
                x1, y1 = int((c + 1) * cell_w), int((r + 1) * cell_h)
                draw.rectangle([x0, y0, x1, y1], outline=(255, 40, 40, 220), width=2)

    return blended.convert("RGB")


# --- Sidebar Controls ---
with st.sidebar:
    st.header("Settings")
    compression = st.selectbox("Patch Pruning Compression (%)", [0, 25, 50, 75], index=0)
    mode = st.radio("Retrieval Mode", ["Hybrid (Visual + OCR RRF)", "Visual Only", "OCR Only"])
    top_k = st.slider("Top-k Pages", min_value=1, max_value=5, value=3)
    show_heatmap = st.checkbox("Show MaxSim Patch Heatmap", value=True)
    api_key_input = st.text_input("GEMINI_API_KEY (optional if set in env)", type="password")
    if api_key_input:
        os.environ["GEMINI_API_KEY"] = api_key_input

img_lookup, ocr_lookup, ocr_retriever, qdrant_client, idx_stats, q_vecs, eval_queries = load_resources(
    compression
)
st.sidebar.json(idx_stats)

# --- Query Input ---
if eval_queries and q_vecs:
    options = [f"[{i}] {q['question']}" for i, q in enumerate(eval_queries)]
    selected = st.selectbox("Pick an evaluation question (pre-embedded ColQwen query):", options)
    q_idx = int(selected.split("]")[0][1:])
    query_text = eval_queries[q_idx]["question"]
    query_vec = q_vecs.get(f"q_{q_idx}")
else:
    query_text = st.text_input("Enter query (OCR-BM25 mode if no GPU query embeddings):", "")
    query_vec = None

if st.button("Retrieve & Answer", type="primary") and query_text:
    if mode == "OCR Only" or query_vec is None:
        hits = ocr_retriever.search(query_text, k=top_k)
    elif mode == "Visual Only":
        hits = search_visual(qdrant_client, query_vec, k=top_k)
    else:
        v_hits = search_visual(qdrant_client, query_vec, k=10)
        o_hits = ocr_retriever.search(query_text, k=10)
        hits = reciprocal_rank_fusion(v_hits, o_hits, k=top_k)

    for h in hits:
        key = (h["doc_id"], h["page_num"])
        h["image_path"] = img_lookup[key]
        h["text"] = ocr_lookup.get(key, "")

    col_ans, col_ev = st.columns([1, 1.3])
    with col_ans:
        st.subheader("Answer (Gemini Vision)")
        if os.environ.get("GEMINI_API_KEY"):
            with st.spinner("Generating cited answer..."):
                res = answer_with_gemini(query_text, hits, include_ocr=(mode != "Visual Only"))
            st.markdown(res["answer"])
            st.caption(f"Model: {res['model']} | Latency: {res['latency_ms']} ms")
        else:
            st.info("Set GEMINI_API_KEY in the sidebar to generate the answer.")

        st.subheader("Retrieved Pages")
        for rank, h in enumerate(hits, start=1):
            st.write(f"**#{rank}** `{h['doc_id']} p.{h['page_num']}` — score: `{h['score']:.4f}`")

    with col_ev:
        st.subheader("Evidence View (Top-1 Page + MaxSim Heatmap)")
        top_hit = hits[0]
        page_img = Image.open(top_hit["image_path"]).convert("RGB")
        if show_heatmap and query_vec is not None and "grid_h" in top_hit:
            full_vec_path = Path("embeddings/page_vecs") / f"{top_hit['doc_id']}__p{top_hit['page_num']:04d}.npy"
            doc_vecs = np.load(full_vec_path)
            page_img = overlay_patch_heatmap(
                page_img, query_vec, doc_vecs, top_hit["grid_h"], top_hit["grid_w"]
            )
        st.image(page_img, caption=f"{top_hit['doc_id']} p.{top_hit['page_num']}", width="stretch")

