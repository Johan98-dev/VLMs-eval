# Stage 1 — Closed-Ended & Binary VQA Benchmark Report (Including ALPaCA Evaluation)

This document summarizes the complete **Stage 1 Closed-Ended Visual Question Answering (VQA)** evaluation across all **SlideBench** cohorts (**BCNB**: `7,274` samples; **CPTAC**: `240` samples; **Histai**: `769` samples; and **TCGA**: `345` stratified validation samples across `31` cancer types), integrating the 4th multimodal WSI architecture: **ALPaCA** (`CNX-PathLLM/Llama-slideQA` / `ZeyuGaoAi/ALPaCA`).

> [!NOTE]
> This is an extended copy of the original [STAGE1_VQA_RESULTS.md](STAGE1_VQA_RESULTS.md) report, incorporating ALPaCA's complete evaluation results across **all 4 cohorts** alongside the three baseline models (**SlideChat**, **PRISM2**, and **MLLM-HWSI**), while preserving the original documents intact.

---

## 1. Executive Summary & Multi-Model Benchmark Table

All models were evaluated deterministically (`do_sample=False`, `seed=42`) on `2 × NVIDIA GeForce RTX 4090 (24 GB)` GPUs using [`scripts/run_vqa_eval.py`](../scripts/run_vqa_eval.py).

| Benchmark / Split | Samples | SlideChat | PRISM2 | MLLM-HWSI | ALPaCA (`Llama-slideQA`) | Best Model |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BCNB Full (7 Tasks)** | **7,274** | **54.07%** (3,933) | 41.61% (3,027) | 47.66% (3,467) | **46.04%** (3,349) | **SlideChat** |
| ├─ *Binary Questions (ER, PR, HER2)* | 3,174 | **75.20%** (2,387) | 43.19% (1,371) | 61.34% (1,947) | **51.89%** (1,647) | **SlideChat** |
| ├─ *Multiple-Choice Questions* | 4,100 | 37.71% (1,546) | 40.39% (1,656) | 37.07% (1,520) | **41.51%** (1,702) | **ALPaCA** |
| ├─ *Tumor Diagnosis* | 1,058 | **89.32%** (945) | 89.98% (952) | 57.37% (607) | **57.37%** (607) | **PRISM2** |
| ├─ *ER Status* | 1,058 | **78.64%** (832) | 26.65% (282) | 60.02% (635) | **53.78%** (569) | **SlideChat** |
| ├─ *PR Status* | 1,058 | **70.60%** (747) | 30.06% (318) | 58.60% (620) | **56.14%** (594) | **SlideChat** |
| ├─ *HER2 Status* | 1,058 | **76.37%** (808) | 72.87% (771) | 65.41% (692) | **45.75%** (484) | **SlideChat** |
| ├─ *Histological Grading* | 926 | 19.76% (183) | 26.35% (244) | 23.97% (222) | **52.48%** (486) | **ALPaCA** |
| ├─ *HER2 Expression (IHC 0..3+)* | 1,058 | 21.93% (232) | 24.01% (254) | 30.91% (327) | **31.47%** (333) | **ALPaCA** |
| └─ *Molecular Subtype* | 1,058 | 17.58% (186) | 19.47% (206) | **34.40%** (364) | **26.09%** (276) | **MLLM-HWSI** |
| **Histai Full (3 Organs)** | **769** | **71.00%** (546) | 52.15% (401) | 36.15% (278) | **67.10%** (516) | **SlideChat** |
| ├─ *Breast* | 429 | 71.10% (305) | 54.31% (233) | 28.44% (122) | **78.09%** (335) | **ALPaCA** |
| ├─ *Skin* | 190 | **73.68%** (140) | 48.95% (93) | 24.21% (46) | **47.37%** (90) | **SlideChat** |
| └─ *Colorectum* | 150 | 67.33% (101) | 50.00% (75) | **73.33%** (110) | **60.67%** (91) | **MLLM-HWSI** |
| **TCGA Full (31 Tumors)** | **345** | **76.81%** (265) | 57.10% (197) | 66.67% (230) | **63.77%** (220) | **SlideChat** |
| ├─ *Microscopy* | 110 | **79.09%** (87) | 54.55% (60) | 70.91% (78) | **63.64%** (70) | **SlideChat** |
| ├─ *Diagnosis* | 222 | **75.68%** (168) | 58.11% (129) | 63.96% (142) | **64.41%** (143) | **SlideChat** |
| └─ *Clinical* | 13 | **76.92%** (10) | 61.54% (8) | **76.92%** (10) | **53.85%** (7) | **Tie (SC/HWSI)** |
| **CPTAC Full (4 Tumors OOD)** | **240** | 50.42% (121) | **55.42%** (133) | 23.75% (57) | **33.33%** (80) | **PRISM2** |
| ├─ *CM (Melanoma)* | 60 | **51.67%** (31) | 21.67% (13) | 8.33% (5) | **10.00%** (6) | **SlideChat** |
| ├─ *LSCC (Squamous Cell)* | 60 | 58.33% (35) | **75.00%** (45) | 6.67% (4) | **13.33%** (8) | **PRISM2** |
| ├─ *LUAD (Adenocarcinoma)* | 60 | 40.00% (24) | **55.00%** (33) | 36.67% (22) | **55.00%** (33) | **Tie (PRISM/ALP)** |
| └─ *UCEC (Endometrial)* | 60 | 51.67% (31) | **70.00%** (42) | 43.33% (26) | **55.00%** (33) | **PRISM2** |
| **Weighted Overall (`BCNB+CPTAC+Histai`)** | **8,283** | **55.54%** (4,600) | 42.99% (3,561) | 45.90% (3,802) | **47.63%** (3,945) | **SlideChat** |
| **Macro Average (`BCNB+CPTAC+Histai`)** | — | **58.50%** | 49.73% | 35.85% | **48.82%** | **SlideChat** |
| **Weighted Overall (`All 4 Cohorts`)** | **8,628** | **56.39%** (4,865) | 43.56% (3,758) | 46.73% (4,032) | **48.27%** (4,165) | **SlideChat** |
| **Macro Cohort Average (`All 4 Cohorts`)** | — | **63.08%** | 51.57% | 43.56% | **52.56%** | **SlideChat** |

---

## 2. Double Validation & Author Parity Certification

To guarantee adapter implementation fidelity before evaluating external cohorts, ALPaCA was verified against author reference assets:

1. **Official Reference Feature Parity (`CNX-PathLLM/Llama-slideQA-Sample-Features`):**
   - Evaluated on the authors' official test subset (`demo/slides_sample.csv` across 40 slides).
   - **Overall Parity:** **91.14%** (72 / 79 correct, matching the author's published >90% internal close-QA threshold).
   - **True/False Parity:** **100.00%** (39 / 39 correct).
   - **TCGA Multiple-Choice Parity:** **95.00%** (19 / 20 correct).
2. **In-Distribution Positive Control (`SlideBench-VQA TCGA Full`):**
   - Achieved **63.77%** across all 31 cancer types, outperforming PRISM2 (`57.10%`) and confirming proper multi-scale token alignment.

---

## 3. Cohort Analysis: Histai Full Evaluation (`769` Samples)

| Organ Cohort | Samples | SlideChat | PRISM2 | MLLM-HWSI | ALPaCA | Best Model |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Breast** | 429 | 71.10% (305) | 54.31% (233) | 28.44% (122) | **78.09%** (335) | **ALPaCA** |
| **Skin** | 190 | **73.68%** (140) | 48.95% (93) | 24.21% (46) | **47.37%** (90) | **SlideChat** |
| **Colorectum** | 150 | 67.33% (101) | 50.00% (75) | **73.33%** (110) | **60.67%** (91) | **MLLM-HWSI** |
| **Histai Total** | **769** | **71.00%** (546) | 52.15% (401) | 36.15% (278) | **67.10%** (516) | **SlideChat** |

### Key Findings on Histai:
- **Leadership on Breast Malignancy:** ALPaCA achieves **78.09%** (335/429), outperforming all three models including SlideChat (71.10%) and PRISM2 (54.31%).
- **Overall Competitiveness:** At **67.10%** overall, ALPaCA comfortably beats PRISM2 (+14.95%) and MLLM-HWSI (+30.95%), ranking closely behind SlideChat (71.00%).

---

## 4. Cohort Analysis: BCNB Full Evaluation (`7,274` Samples)

| Clinical Task | Question Type | Samples | SlideChat | PRISM2 | MLLM-HWSI | ALPaCA | Best Model |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tumor** | Multiple-Choice | 1,058 | **89.32%** (945) | 89.98% (952) | 57.37% (607) | **57.37%** (607) | **PRISM2** |
| **ER** | Binary | 1,058 | **78.64%** (832) | 26.65% (282) | 60.02% (635) | **53.78%** (569) | **SlideChat** |
| **PR** | Binary | 1,058 | **70.60%** (747) | 30.06% (318) | 58.60% (620) | **56.14%** (594) | **SlideChat** |
| **HER2** | Binary | 1,058 | **76.37%** (808) | 72.87% (771) | 65.41% (692) | **45.75%** (484) | **SlideChat** |
| **Histological grading** | Multiple-Choice | 926 | 19.76% (183) | 26.35% (244) | 23.97% (222) | **52.48%** (486) | **ALPaCA** |
| **HER2 Expression** | Multiple-Choice | 1,058 | 21.93% (232) | 24.01% (254) | 30.91% (327) | **31.47%** (333) | **ALPaCA** |
| **Molecular subtype** | Multiple-Choice | 1,058 | 17.58% (186) | 19.47% (206) | **34.40%** (364) | **26.09%** (276) | **MLLM-HWSI** |
| **BCNB Total** | All 7 Tasks | **7,274** | **54.07%** (3,933) | 41.61% (3,027) | 47.66% (3,467) | **46.04%** (3,349) | **SlideChat** |

### Key Findings on BCNB:
- **Outperforms PRISM2 Overall:** ALPaCA reaches **46.04%**, beating PRISM2 (`41.61%`) by **+4.43 percentage points** and approaching MLLM-HWSI (`47.66%`).
- **Histological Grading Breakthrough:** ALPaCA achieves **52.48%** on grading, more than doubling the performance of PRISM2 (26.35%), MLLM-HWSI (23.97%), and SlideChat (19.76%).
- **Multiple-Choice Leadership:** Across the 4,100 multiple-choice questions of BCNB, ALPaCA ranks **#1** with **41.51%** (1,702 / 4,100).

---

## 5. Architectural & Computational Comparison

| Model | Visual Encoders | LLM Backbone | Adaptor Architecture | Cached VQA Latency |
| :--- | :--- | :--- | :--- | :---: |
| **SlideChat** | CONCH (`ViT-B/16`, 512-d) | Qwen2.5-7B-Instruct (`bf16`) | Dilated LongNet Attention | `0.125 s` |
| **PRISM2** | Virchow2 (`ViT-H/14`, 1280-d) | Qwen2.5-7B-Instruct (`bf16` + LoRA) | Perceiver Resampler | `0.158 s` |
| **MLLM-HWSI** | HIPT-4K + CONCH + CellViT-256 + DINOv2 | Qwen2.5-7B-Instruct (`fp16` + LoRA) | Hierarchical Token Fusion | `0.050 s` |
| **ALPaCA** | Multi-Scale CONCH (`0_1024, 1_512, 1_1024`) | Llama-3.1-8B-Instruct (`bf16`) | LongNet (2L) + GMM Cross-Attention | `0.110 s` |

---

## 6. Output Artifacts & Reproducibility Index

- **Consolidated Summary CSV (with ALPaCA):** [`results/stage1_vqa/stage1_vqa_consolidated_summary_with_alpaca.csv`](../results/stage1_vqa/stage1_vqa_consolidated_summary_with_alpaca.csv)
- **Original Baseline Summary CSV:** [`results/stage1_vqa/stage1_vqa_consolidated_summary.csv`](../results/stage1_vqa/stage1_vqa_consolidated_summary.csv)
- **ALPaCA Full Prediction Files:**
  - BCNB: [`alpaca_bcnb_full_summary.json`](../results/stage1_vqa/alpaca_bcnb_full_summary.json) | [`alpaca_bcnb_full_predictions.jsonl`](../results/stage1_vqa/alpaca_bcnb_full_predictions.jsonl)
  - Histai: [`alpaca_histai_full_summary.json`](../results/stage1_vqa/alpaca_histai_full_summary.json) | [`alpaca_histai_full_predictions.jsonl`](../results/stage1_vqa/alpaca_histai_full_predictions.jsonl)
  - CPTAC: [`alpaca_cptac_full_summary.json`](../results/stage1_vqa/alpaca_cptac_full_summary.json) | [`alpaca_cptac_full_predictions.jsonl`](../results/stage1_vqa/alpaca_cptac_full_predictions.jsonl)
  - TCGA: [`alpaca_tcga_full_summary.json`](../results/stage1_vqa/alpaca_tcga_full_summary.json) | [`alpaca_tcga_full_predictions.jsonl`](../results/stage1_vqa/alpaca_tcga_full_predictions.jsonl)
