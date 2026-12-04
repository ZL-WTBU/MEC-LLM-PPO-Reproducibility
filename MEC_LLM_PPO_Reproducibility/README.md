# MEC LLM-PPO reproducibility package

This package accompanies the revisions to manuscript electronics-4614444. It contains the simulator, policy and student training programs, completed checkpoints, annotation inputs and records, raw evaluations, processed results, and the result figures for Section 4.

## Directory map

| Directory | Contents |
|---|---|
| annotation/ | Exact system prompt, JSON schema, run metadata, and recorded request and response |
| datasets/ | Simulated states and archived teacher labels |
| semantic/, environment/ | Simulator and training and evaluation implementation |
| runs/ | Trained student and policy checkpoints and archived model results |
| outputs/ | Episode evaluations, queue diagnostics, and student and teacher agreement records |
| result_tables/ | Numerical comparisons and validation summaries |
| manuscript_figures/ | Submitted figures, data, and plotting code |

## Quick start

Unzip into a writable directory and open the top-level folder in VS Code or a terminal. Select the intended Python interpreter. The archived checkpoints and the commands below were verified using Python 3.14.6, NumPy 2.5.2, pandas 3.0.6, Matplotlib 3.11.1, Gymnasium 1.4.0, PyTorch 2.15.0+cpu, and Stable-Baselines3 2.9.2 on Windows. Install the dependencies with the chosen interpreter.

```text
python -m pip install -r requirements.txt
python 00_reproduce.py
python 00_reproduce.py --mode smoke
```

The default command regenerates Figures 4–10 from archived data. It writes a new directory under outputs/reproduced_manuscript_figures_*. Smoke mode loads six saved policies and compares four metrics against the archived test records for one common episode. For plotting alone, NumPy, pandas and Matplotlib suffice. Figures already supplied in manuscript_figures/figures can be opened without Python. Fonts may differ across systems, with Times New Roman preferred.

## Re-evaluate saved models

| Objective | Command | Output |
|---|---|---|
| Main comparison and training-level confidence intervals | python 00_reproduce.py --mode main | outputs/round2_final_evaluation_* |
| Fixed policies, three workload scenarios and queue/resource diagnosis | python 11_round2_main_evaluation.py | outputs/round2_diagnostics_* |
| Low-load queue recovery | python 15_round2_low_load.py | outputs/round2_diagnostics_* |
| Student validation and physical consistency | python 10_round2_student_quality.py | outputs/round2_student_quality_* |
| Check the archived Max–Flash pairings and recompute agreement | python 19_round2_teacher_agreement.py | outputs/round2_teacher_agreement/agreement.json |
| Original environmental variations and 6/8 active users | python 06_evaluate_frozen.py | outputs/frozen_eval_* |

These commands use fixed folds and saved models. Evaluation and plotting make no teacher API calls. All methods share five evaluation seeds per condition. Seed 1–5 in the manuscript identify independent training runs. The CSV files retain the engine's numerical seed values for reproduction. The main comparison uses five independent runs where specified in the manuscript. Archived SAC and LearnedEncoder-PPO each use two.

## Locate the evidence

| Manuscript item | File or directory |
|---|---|
| Figures 4–10 | manuscript_figures/figures/ |
| Values plotted in each panel, including Figure 5 seed markers | manuscript_figures/plot_data/ |
| Source CSVs used by the figure script | manuscript_figures/source_data/ |
| Validation scores, paired confidence intervals, queue decomposition, and additional workloads | result_tables/ |
| Episode records and independent training-run means | outputs/round2_final_evaluation_20261119_112341_342145/ |
| Three primary workloads, including fixed baselines and per-slot actions | outputs/round2_diagnostics_20261118_220805_619405/ |
| Matched Qwen Max and Flash results on the 30 states used in Section 4.2 | outputs/round2_teacher_agreement/ |
| Low-load traces | outputs/round2_diagnostics_20261118_211510_028130/ |
| Original generalization and overhead records | runs/v257_generalization/ and runs/v258_overhead/ |
| Checkpoints | runs/; see model_inventory.csv |
| Teacher prompts and schema | annotation/ and semantic/teacher_prompt_v22.py |
| Sample states and authentic teacher response records | datasets/peak_teacher_pool_v254/ |

The prompt example was reconstructed with the original versioned template and verified against the recorded request hash. The archive includes the exact system prompt and user-input template, output schema, model identifiers, call dates and archived responses. These records reproduce the teacher supervision used by this revision. API snapshots or service behavior may change.

## Training and provenance

The numbered training entry points are 03 (student distillation), 04 (PPO), 05 (SAC or learned encoder), and 12–14 (additional round-two seeds and the matched rule-supervised student). Scripts with explicit training options may take hours. The original archived weights are under runs/v254*, runs/v255*, and runs/v256*. Round-two weights are under runs/round2*. Use fresh output directories for repeat training. The archival directories keep their original names so the supplied scripts can locate their inputs.

Script 02 generates teacher prompts by default. It contacts a service only with the explicit --execute option, a positive --max-calls limit, and credentials supplied by the user environment. The archived Max–Flash comparison can be recomputed locally with script 19. It reads the original Flash labels, the same sampled prompts, and the Max responses dated 23 November 2026 (UTC). Paid requests require an explicit execution flag and credentials supplied in the calling environment. No API keys are distributed. The experimental setting is a simulated ten-device, single-edge-server topology.

SHA256SUMS.txt lists the files as delivered. Additional figure or evaluation runs create new output files. The delivery does not require retraining or paid annotation to regenerate figures or verify frozen policies.
