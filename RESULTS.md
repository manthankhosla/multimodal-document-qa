# Evaluation Results

- **Corpus:** 4 PDFs, 100 pages (180 DPI portrait PNGs)
- **Embedding Model:** `vidore/colqwen2.5-v0.2` (`float16`, dim=128, avg 742.0 patches/page, 0.975s/page on Colab T4)
- **Evaluation Set:** 40 questions across 4 documents (research paper, datasheet, financial tables, scanned report)

## Retrieval & Pruning Benchmark

| Setup | Hit@1 (%) | Hit@3 (%) | Hit@5 (%) | Avg Query Latency (ms) | Vector/Text Size (MB) |
|---|---:|---:|---:|---:|---:|
| OCR-only (Tesseract + BM25) | 52.5 | 72.5 | 77.5 | 0.73 | 0.28 |
| Visual-only (ColQwen2.5, 0% prune) | 77.5 | 90.0 | 92.5 | 98.53 | 18.13 |
| Visual-only (ColQwen2.5, 25% prune) | 62.5 | 85.0 | 95.0 | 84.05 | 13.6 |
| Visual-only (ColQwen2.5, 50% prune) | 65.0 | 87.5 | 95.0 | 65.76 | 9.07 |
| Visual-only (ColQwen2.5, 75% prune) | 62.5 | 82.5 | 95.0 | 42.57 | 4.54 |
| Hybrid (Visual 0% + OCR RRF) | 65.0 | 80.0 | 87.5 | 97.19 | 18.41 |

## Honest Failure Cases (Missed at Top-5)

1. **[Hybrid] Q3:** "What is the ViDoRe benchmark introduced in Section 3 of the ColPali paper?" — Expected `colpali_paper p.4`, got `colpali_paper p.2, colpali_paper p.10, colpali_paper p.19`.
2. **[Hybrid] Q11:** "Which years are covered in the Federal Reserve Banks Combined Financial Statements?" — Expected `fed_financial_tables p.1`, got `fed_financial_tables p.4, fed_financial_tables p.17, fed_financial_tables p.13`.
3. **[Hybrid] Q20:** "Compare the 2025 vs 2024 figures across both the Combined Statements of Condition and Combined Statements of Operations." — Expected `fed_financial_tables p.6, fed_financial_tables p.7`, got `fed_financial_tables p.3, fed_financial_tables p.17, fed_financial_tables p.24`.
