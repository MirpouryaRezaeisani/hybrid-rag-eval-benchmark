# Hybrid RAG & Reranking Evaluation Benchmark

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![FAISS](https://img.shields.io/badge/Retrieval-FAISS%20%2B%20BM25-blue.svg)](https://github.com/facebookresearch/faiss)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A controlled benchmark comparing **Dense Retrieval**, **Hybrid Search (BM25 + Dense via Reciprocal Rank Fusion)**, and **Hybrid + Cross-Encoder Reranking** on retrieval accuracy, inference latency, end-to-end answer quality, and NLI faithfulness on a single NVIDIA Tesla T4 GPU.

> **Headline Finding:** **Hybrid (BM25 + Dense RRF)** achieved the strongest retrieval performance (**90.5% Hit@5**, **79.46% MRR@5**, **+6.0% Hit@1** over Dense-Only) at only **47.53 ms/query**. In contrast, adding an out-of-the-box Cross-Encoder reranker (`bge-reranker-base`) increased retrieval latency nearly **10× (452.9 ms)** while degrading `Hit@1` by **14 percentage points** on SQuAD passages—demonstrating that rerankers must be benchmarked rather than assumed to improve every domain.

---

## 1. Motivation

Building a basic RAG prototype is straightforward, but production and research-grade RAG systems require quantifying three core trade-offs:
1. **Lexical vs. Semantic Retrieval:** Does combining exact keyword matching (`BM25`) with dense embeddings (`FAISS`) meaningfully improve top-k recall?
2. **Reranking ROI:** Does a Cross-Encoder reranker justify its latency overhead on encyclopedic QA passages?
3. **Failure Attribution:** When a RAG system gives a poor answer, is the bottleneck **retrieval** (missing context) or **generation** (LLM failing to extract/format the answer)?

---

## 2. Experimental Setup

| Component | Configuration |
| :--- | :--- |
| **Knowledge Base** | Deduplicated `rajpurkar/squad` (validation split) passage corpus |
| **Evaluation Set** | 200 queries for retrieval metrics; 60-query subset for end-to-end generation & NLI |
| **Dense Retriever** | `BAAI/bge-small-en-v1.5` + `FAISS IndexFlatIP` (normalized cosine similarity) |
| **Sparse Retriever** | `BM25Okapi` (exact lexical matching) |
| **Fusion Method** | Reciprocal Rank Fusion (RRF, $k=60$, top-20 candidates per retriever) |
| **Cross-Encoder Reranker** | `BAAI/bge-reranker-base` (reranking top-20 hybrid candidates) |
| **Generator LLM** | `Qwen/Qwen2.5-1.5B-Instruct` (4-bit NF4 quantization, greedy decoding, top-3 contexts) |
| **Faithfulness Judge** | `cross-encoder/nli-deberta-v3-small` (Context $\rightarrow$ Answer entailment probability) |
| **Hardware** | Single NVIDIA Tesla T4 GPU (16 GB VRAM) |

---

## 3. Results

![RAG Benchmark Results](assets/rag_benchmark_results.png)

| Pipeline | Hit@1 (%) | Hit@5 (%) | MRR@5 (%) | Avg Retrieval Latency (ms) | Answer F1 (%) | NLI Faithfulness (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense-Only (FAISS) | 65.50 | 85.50 | 72.81 | **21.33** | **36.32** | 5.20 |
| **Hybrid (BM25 + Dense RRF)** | **71.50** | **90.50** | **79.46** | 47.53 | 35.92 | 5.33 |
| Hybrid + Reranker | 57.50 | 80.50 | 65.77 | 452.90 | 32.53 | **7.43** |

---

## 4. Error Analysis (Retrieval vs. Generation Bottlenecks)

Auditing the 60 end-to-end queries on the top-performing retriever (**Hybrid BM25 + Dense RRF**, `results/error_analysis.json`):

- **Retrieval Misses (gold passage not in top-3):** **10 / 60 (16.7%)**
- **Generation Failures (gold passage retrieved, yet Answer F1 < 40):** **30 / 60 (50.0%)**

This breakdown shows that **75% of end-to-end errors occurred downstream of successful retrieval**, pointing to generator conciseness/extraction alignment rather than retrieval recall as the primary bottleneck for small (1.5B) instruction-tuned models.

---

## 5. Key Takeaways

1. **Hybrid RRF is the Clear Pareto Winner:** Combining BM25 and dense retrieval boosted `Hit@1` from **65.5% to 71.5%** and `Hit@5` from **85.5% to 90.5%** for just **+26.2 ms** of latency.
2. **Rerankers Are Not a Free Lunch:** Passing 20 RRF candidates through `bge-reranker-base` increased latency **9.5×** (`47.53 ms` $\rightarrow$ `452.90 ms`) and dropped `MRR@5` from **79.46% to 65.77%**. Out-of-the-box cross-encoders can misrank short, entity-heavy Wikipedia passages when not calibrated or fine-tuned for the target distribution.
3. **Better Retrieval Doesn't Automatically Raise Token F1:** Despite Hybrid's +6.65% MRR@5 advantage over Dense-Only, end-to-end Answer F1 remained nearly flat (**35.92% vs. 36.32%**), confirming that a 1.5B 4-bit generator's verbosity and extraction accuracy bottleneck SQuAD-style exact-span F1.

---

## 6. Methodological Notes & Limitations

- **Extractive F1 vs. Generative Verbosity:** SQuAD gold answers are typically 1–4 word spans, whereas `Qwen2.5-1.5B-Instruct` often produces complete sentences, penalizing token-level F1 precision even when semantically correct.
- **NLI Premise Truncation:** The low absolute NLI faithfulness scores (5.2%–7.4%) reflect feeding concatenated top-3 passages (up to 1,500 characters) into `nli-deberta-v3-small` (512-token limit), which truncates supporting evidence and biases predictions toward `neutral`. Sentence-level claim decomposition (e.g., RAGAS-style atomic fact verification) is needed for calibrated faithfulness scoring.

---

## 7. Reproducibility

1. Open `notebooks/hybrid_rag_eval_benchmark.ipynb` in Google Colab.
2. Select **Runtime -> Change runtime type -> T4 GPU**.
3. Run all cells sequentially (~15–20 minutes total runtime). All metrics, plots, generation logs, and error analyses are saved automatically.
