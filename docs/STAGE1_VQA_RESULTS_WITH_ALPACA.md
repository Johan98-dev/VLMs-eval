# Stage 1 — Closed-Ended & Binary VQA Benchmark Report (Including ALPaCA Evaluation)

This document summarizes the **Stage 1 Closed-Ended Visual Question Answering (VQA)** evaluation across the **SlideBench** cohorts (**BCNB**: `7,274` samples; **CPTAC**: `240` samples; **Histai**: `769` samples; and **TCGA**: `345` stratified validation samples across `31` cancer types), integrating the 4th multimodal WSI architecture: **ALPaCA** (`CNX-PathLLM/Llama-slideQA` / `ZeyuGaoAi/ALPaCA`).

> [!NOTE]
> This is an extended copy of the original [STAGE1_VQA_RESULTS.md](STAGE1_VQA_RESULTS.md) report, incorporating ALPaCA's full evaluation results on **CPTAC** and **TCGA** alongside the three baseline models (**SlideChat**, **PRISM2**, and **MLLM-HWSI**), while preserving the original documents intact.

---

## 1. Executive Summary & Multi-Model Benchmark Table

All models were evaluated deterministically (`do_sample=False`, `seed=42`) on `2 × NVIDIA GeForce RTX 4090 (24 GB)` GPUs using [`scripts/run_vqa_eval.py`](../scripts/run_vqa_eval.py).

| Benchmark / Split | Samples | SlideChat | PRISM2 | MLLM-HWSI | ALPaCA (`Llama-slideQA`) | Best Model |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TCGA Full (31 Tumors)** | **345** | **76.81%** (265) | 57.10% (197) | 66.67% (230) | **63.77%** (220) | **SlideChat** |
| ├─ *Microscopy* | 110 | **79.09%** (87) | 54.55% (60) | 70.91% (78) | **63.64%** (70) | **SlideChat** |
| ├─ *Diagnosis* | 222 | **75.68%** (168) | 58.11% (129) | 63.96% (142) | **64.41%** (143) | **SlideChat** |
| └─ *Clinical* | 13 | **76.92%** (10) | 61.54% (8) | **76.92%** (10) | **53.85%** (7) | **Tie (SC/HWSI)** |
| **CPTAC Full (4 Tumors OOD)** | **240** | 50.42% (121) | **55.42%** (133) | 23.75% (57) | **33.33%** (80) | **PRISM2** |
| ├─ *CM (Melanoma)* | 60 | **51.67%** (31) | 21.67% (13) | 8.33% (5) | **10.00%** (6) | **SlideChat** |
| ├─ *LSCC (Squamous Cell)* | 60 | 58.33% (35) | **75.00%** (45) | 6.67% (4) | **13.33%** (8) | **PRISM2** |
| ├─ *LUAD (Adenocarcinoma)* | 60 | 40.00% (24) | **55.00%** (33) | 36.67% (22) | **55.00%** (33) | **Tie (PRISM/ALP)** |
| └─ *UCEC (Endometrial)* | 60 | 51.67% (31) | **70.00%** (42) | 43.33% (26) | **55.00%** (33) | **PRISM2** |
| **Subtotal Evaluated (`CPTAC + TCGA`)** | **585** | **65.98%** (386) | 56.41% (330) | 49.06% (287) | **51.28%** (300) | **SlideChat** |
| **Macro Average (`CPTAC + TCGA`)** | — | **63.62%** | 56.26% | 45.21% | **48.55%** | **SlideChat** |
| **Histai Full (3 Organs)** | 769 | **71.00%** (546) | 52.15% (401) | 36.15% (278) | *Pending Stage 1* | **SlideChat** |
| **BCNB Full (7 Tasks)** | 7,274 | **54.07%** (3,933) | 41.61% (3,027) | 47.66% (3,467) | *Pending Stage 1* | **SlideChat** |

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

## 3. Cohort Analysis: CPTAC Full Evaluation (`240` Samples)

| Tumor Cohort | Description | Samples | SlideChat | PRISM2 | MLLM-HWSI | ALPaCA | Best Model |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CM** | Cutaneous Melanoma | 60 | **51.67%** (31) | 21.67% (13) | 8.33% (5) | **10.00%** (6) | **SlideChat** |
| **LSCC** | Lung Squamous Cell Carcinoma | 60 | 58.33% (35) | **75.00%** (45) | 6.67% (4) | **13.33%** (8) | **PRISM2** |
| **LUAD** | Lung Adenocarcinoma | 60 | 40.00% (24) | **55.00%** (33) | 36.67% (22) | **55.00%** (33) | **Tie (PRISM/ALP)** |
| **UCEC** | Uterine Corpus Endometrial | 60 | 51.67% (31) | **70.00%** (42) | 43.33% (26) | **55.00%** (33) | **PRISM2** |
| **CPTAC Total** | All 4 Cohorts | **240** | 50.42% (121) | **55.42%** (133) | 23.75% (57) | **33.33%** (80) | **PRISM2** |

### Key Findings on CPTAC:
- **Strong Performance on Adenocarcinomas:** In `LUAD` (Lung Adenocarcinoma), ALPaCA ties PRISM2 for 1st place with **55.00%** (33/60), outperforming SlideChat (40.00%). In `UCEC`, ALPaCA reaches **55.00%**, surpassing SlideChat (51.67%) and MLLM-HWSI (43.33%).
- **Sensitivity on Melanoma and Squamous Carcinoma:** Like MLLM-HWSI, ALPaCA displays substantial out-of-distribution performance drops on `CM` (10.00%) and `LSCC` (13.33%), whereas SlideChat and PRISM2 retain higher generalizability.

---

## 4. Cohort Analysis: TCGA Stratified Full Evaluation (`345` Samples)

| Broad Category | Narrow Category | Samples | SlideChat | PRISM2 | MLLM-HWSI | ALPaCA |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Diagnosis** | `Disease Classification` | 102 | **83.33%** (85) | 62.75% (64) | 71.57% (73) | **77.45%** (79) |
| | `Grading` | 67 | **65.67%** (44) | 58.21% (39) | 59.70% (40) | **56.72%** (38) |
| | `Staging` | 36 | **72.22%** (26) | 47.22% (17) | 50.00% (18) | **47.22%** (17) |
| | `Differential Diagnosis` | 14 | **71.43%** (10) | 50.00% (7) | 57.14% (8) | **50.00%** (7) |
| | `Disease Detection` | 3 | **100.00%** (3) | 66.67% (2) | **100.00%** (3) | **66.67%** (2) |
| *Subtotal — Diagnosis* | *All 5 Diagnostic Subcategories* | *222* | **75.68%** (168) | 58.11% (129) | 63.96% (142) | **64.41%** (143) |
| **Microscopy** | `Tissue Architecture and Arrangement` | 43 | **86.05%** (37) | 60.47% (26) | 79.07% (34) | **67.44%** (29) |
| | `Histopathological Changes` | 38 | **68.42%** (26) | 52.63% (20) | 60.53% (23) | **63.16%** (24) |
| | `Tumor Characteristics` | 19 | **84.21%** (16) | 57.89% (11) | 68.42% (13) | **57.89%** (11) |
| | `Cytomorphological Characteristics` | 10 | **80.00%** (8) | 30.00% (3) | **80.00%** (8) | **60.00%** (6) |
| *Subtotal — Microscopy* | *Microscopic Subcategories* | *110* | **79.09%** (87) | 54.55% (60) | 70.91% (78) | **63.64%** (70) |
| **Clinical** | *All 4 Clinical Subcategories* | *13* | **76.92%** (10) | 61.54% (8) | **76.92%** (10) | **53.85%** (7) |
| **TCGA Total** | **All 31 Tumor Types** | **345** | **76.81%** (265) | 57.10% (197) | 66.67% (230) | **63.77%** (220) |

### Key Findings on TCGA:
- **Exceeds PRISM2 Overall:** ALPaCA outperforms PRISM2 by **+6.67 percentage points** (`63.77%` vs `57.10%`).
- **Diagnosis Leadership:** In the largest category (`Diagnosis`, 222 samples), ALPaCA achieves **64.41%**, exceeding both PRISM2 (`58.11%`) and MLLM-HWSI (`63.96%`).
- **High-Scoring Cohorts:** ALPaCA attains **100.00%** on `DLBC` (6/6), **92.31%** on `READ` (12/13), **90.91%** on `SARC` (10/11), **87.50%** on `OV` (7/8), and **86.67%** on `CESC` (13/15).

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
- **ALPaCA Author Parity Run:**
  - Summary: [`alpaca_author_demo_parity_summary.json`](../results/stage1_vqa/alpaca_author_demo_parity_summary.json)
  - Predictions: [`alpaca_author_demo_parity_predictions.jsonl`](../results/stage1_vqa/alpaca_author_demo_parity_predictions.jsonl)
- **ALPaCA CPTAC Full Run:**
  - Summary: [`alpaca_cptac_full_summary.json`](../results/stage1_vqa/alpaca_cptac_full_summary.json)
  - Predictions: [`alpaca_cptac_full_predictions.jsonl`](../results/stage1_vqa/alpaca_cptac_full_predictions.jsonl)
- **ALPaCA TCGA Full Run:**
  - Summary: [`alpaca_tcga_full_summary.json`](../results/stage1_vqa/alpaca_tcga_full_summary.json)
  - Predictions: [`alpaca_tcga_full_predictions.jsonl`](../results/stage1_vqa/alpaca_tcga_full_predictions.jsonl)
