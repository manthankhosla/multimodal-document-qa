"""Stage 5: Vision-first answer generation using Gemini (free tier) with page citations."""

import argparse
import os
import time
from pathlib import Path

from google import genai
from PIL import Image


DEFAULT_MODEL = "gemini-3.8-flash"


def answer_with_gemini(
    query: str,
    retrieved_pages: list[dict],
    include_ocr: bool = False,
    model_name: str = DEFAULT_MODEL,
) -> dict:
    """Send top-k page images (and optional OCR text) to Gemini and return cited answer."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY not set. Run: $env:GEMINI_API_KEY='your-key' (free at aistudio.google.com)."
        )

    client = genai.Client(api_key=api_key)

    # Build multimodal prompt: system instructions + each retrieved page image (+ optional OCR).
    contents: list = [
        (
            "You are a precise document QA assistant. Answer the question using ONLY the "
            "provided document pages. Cite every fact inline as [doc_id p.X]. "
            "If the pages do not contain the answer, say 'Not found in retrieved pages.'\n\n"
            f"Question: {query}\n"
        )
    ]

    citations = []
    for hit in retrieved_pages:
        label = f"{hit['doc_id']} p.{hit['page_num']}"
        citations.append(label)
        contents.append(f"\n--- Page: {label} ---")
        img_path = Path(hit["image_path"])
        contents.append(Image.open(img_path).convert("RGB"))
        if include_ocr and hit.get("text"):
            contents.append(f"OCR text for {label}:\n{hit['text'][:1500]}")

    start = time.perf_counter()
    response = None
    for attempt in range(3):
        try:
            response = client.models.generate_content(model=model_name, contents=contents)
            break
        except Exception as exc:
            if attempt == 2 or "503" not in str(exc) and "429" not in str(exc):
                raise
            time.sleep(2 ** (attempt + 1))
    latency_ms = (time.perf_counter() - start) * 1000.0

    return {
        "answer": response.text.strip(),
        "citations": citations,
        "latency_ms": round(latency_ms, 1),
        "model": model_name,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Test Gemini vision answerer on sample pages.")
    parser.add_argument("--query", type=str, default="What are the GPIO voltage limits or pinout details?")
    parser.add_argument("--doc", type=str, default="pico_datasheet")
    parser.add_argument("--page", type=int, default=4)
    args = parser.parse_args()

    img_path = Path(f"data/pages/{args.doc}/page_{args.page:04d}.png")
    if not img_path.exists():
        raise FileNotFoundError(f"Page image not found: {img_path}")

    res = answer_with_gemini(
        args.query,
        [{"doc_id": args.doc, "page_num": args.page, "image_path": str(img_path)}],
    )
    print(f"Model: {res['model']} | Latency: {res['latency_ms']} ms")
    print(f"Answer:\n{res['answer']}")


if __name__ == "__main__":
    main()

