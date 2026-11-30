# Vision-First Multimodal Document QA (ColQwen2.5 + Qdrant MaxSim)

A vision-first Multimodal Document QA pipeline using late-interaction retrieval (**ColQwen2.5-v0.2**), multi-vector **MaxSim** scoring in **Qdrant**, variance-based **patch pruning**, **Tesseract + BM25** OCR fallback with **Reciprocal Rank Fusion (RRF)**, **Gemini** vision answering with page citations, and a **Streamlit** evidence-heatmap UI.

---

## Architecture

1. **Page Rendering (`render.py`):** PyMuPDF renders each PDF page at `180 DPI`, normalizes landscape pages to portrait (`90°`), saves PNGs + `data/pages/manifest.json`.
2. **Multi-Vector Embedding (`embed_colab.ipynb`):** `vidore/colqwen2.5-v0.2` runs on a free Google Colab T4 (`float16`, `sdpa` attention), extracting visual patch tokens (`<|image_pad|>`) and `(grid_h, grid_w)` layout metadata.
3. **Patch Pruning (`prune.py`):** Variance-based patch pruning keeps the highest-variance patches across the 128-dim embedding space at `25%`, `50%`, and `75%` compression.
4. **Vector Index (`index.py`):** Local Qdrant (`qdrant_db/` or `:memory:`) with a multi-vector `patches` field (`COSINE`, `MultiVectorComparator.MAX_SIM`).
5. **Hybrid Retrieval (`retrieve.py`):** Combines Qdrant MaxSim visual retrieval with Tesseract OCR + `BM25Okapi` via Reciprocal Rank Fusion (`1 / (60 + rank)`), plus per-patch MaxSim heatmap computation.
6. **Vision Answerer (`answer.py`):** Sends top-$k$ retrieved page images (and optional OCR text) to `gemini-3.8-flash`, returning grounded answers with `[doc_id p.X]` citations.
7. **Evidence View (`app.py`):** Streamlit UI showing the cited page overlaid with the patch-level MaxSim heatmap and bounding boxes over top-scoring patches.
8. **Evaluation (`eval.py`):** Benchmarks OCR-only, Visual-only (0/25/50/75% pruning), and Hybrid RRF on 40 questions across 4 real PDFs and writes `RESULTS.md`.

---

## Project Structure

- `render.py` — PDF-to-image renderer (180 DPI, portrait-normalized)
- `embed_colab.ipynb` — Colab T4 notebook for ColQwen2.5-v0.2 page & query embeddings
- `prune.py` — Variance-based patch pruning (0%, 25%, 50%, 75%)
- `index.py` — Qdrant multi-vector MaxSim indexer
- `retrieve.py` — Visual MaxSim, Tesseract OCR + BM25, RRF fusion, and patch heatmap scoring
- `answer.py` — Gemini vision answer generator with page citations
- `app.py` — Streamlit UI with patch-level MaxSim evidence overlay
- `eval.py` — End-to-end retrieval & QA benchmark -> `RESULTS.md`
- `eval_set.json` / `queries.json` — 40-question golden evaluation set across 4 PDFs
- `RESULTS.md` — Measured benchmark results and honest failure cases

---

## Setup & Usage

```powershell
# 1. Install local dependencies
pip install -r requirements.txt
pip install qdrant-client numpy pytesseract rank-bm25 google-genai streamlit

# 2. Render PDFs (put PDFs in data/pdfs/)
python render.py --input data/pdfs --output data/pages --dpi 180 --max-pages 25

# 3. Embed pages & queries on Colab T4 using embed_colab.ipynb, then extract embeddings/

# 4. Run variance-based patch pruning & Qdrant indexing
python prune.py
python index.py --compression 0

# 5. Build OCR cache & test BM25
python retrieve.py --query "Raspberry Pi Pico GPIO pinout"

# 6. Run evaluation -> RESULTS.md
$env:GEMINI_API_KEY="your-key"
python eval.py --eval-answer --answer-limit 8

# 7. Launch Streamlit Evidence UI
streamlit run app.py
```

---

## Results

See [RESULTS.md](RESULTS.md) for the full measured comparison table across OCR-only, Visual-only (0%, 25%, 50%, 75% pruning), and Hybrid RRF, plus honest failure cases.

---

## Limitations

- **Query embedding requires GPU (or pre-embedding):** Running `ColQwen2.5-v0.2` (3B VLM) on a CPU-only laptop is slow, so evaluation queries are pre-embedded on Colab T4 (`query_vecs.npz`), while live arbitrary queries on CPU fall back to OCR-BM25 unless connected to a GPU endpoint.
- **`float16` numerical stability on T4:** Tesla T4 lacks native `bfloat16` tensor cores; 1 of 100 pages (`nasa_scanned_report__p0024.npy`) overflowed to `NaN` in `float16` and required `np.nan_to_num` sanitization before Qdrant ingestion.
- **Unweighted RRF dilution:** Equal-weight RRF between ColQwen2.5 (`77.5% Hit@1`) and Tesseract BM25 (`52.5% Hit@1`) lowered `Hit@1` to `65.0%` because noisy OCR promoted keyword-dense TOC/summary pages; weighted RRF (higher visual weight) is left as future work.
- **No external ViDoRe slice run:** Results are measured on our 4-PDF / 40-question corpus (100 pages capped at 25 pages/PDF), not the full ViDoRe benchmark.

