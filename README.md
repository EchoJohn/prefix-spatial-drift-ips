# Recognition Intact, Coordinates Corrupted: Prefix-Induced Axis-Specific Spatial Drift in Multi-Image MLLMs and Training-Free Isolated-Proposal Selection

[![Template: CVPR 2026](https://img.shields.io/badge/Template-CVPR%202026-blue.svg)](paper/main.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official code, verified experiment logs, figure generation scripts, and **CVPR 2026 LaTeX paper** for our course final project (*Information Retrieval and Artificial Intelligence*, School of Artificial Intelligence, Beijing University of Posts and Telecommunications, 2026).

---

## Core Findings at a Glance

1. **Cross-Family Double Dissociation ($n=32$ fresh path-disjoint MIG-Bench targets, 4 models / 3 independent architectures)**:
   - Prepending an irrelevant large image (`C2`, $448\times448$) triggers statistically significant free-form bounding-box degradation and monotonic downward coordinate drift ($+\Delta y$) across all three general-purpose MLLM families (`Qwen2.5-VL-7B`, `GLM-4.1V-9B`, `InternVL3-8B`; prefix-vs.-suffix $\Delta y$ $p \le 1.1\times 10^{-4}$).
   - On the **exact same pixels and prefix**, discrete Set-of-Mark (`SoM [1..4]`) instance selection remains intact (`Qwen2.5-VL-7B`: 68.8%, `GLM-4.1V-9B`: 75.0%, `InternVL3-8B`: **81.3% invariant across all 4 conditions**).
   - Even 630K multi-image grounding fine-tuning (`Migician-7B`) retains a statistically significant residual downward drift ($p=0.0435$) while reducing single-image precision (`0.511` vs. `0.593–0.681` mIoU).
2. **Causal Proof of Axis-Specific 2D Spatial-Extent Bleed (Equal-Token Test)**:
   - Holding visual token count **strictly identical** (`316.5 tokens`), a wide prefix (`448×112`) selectively drives horizontal drift $+\Delta x$ ($p=0.0053$) and $x$-overflow (`21.9%` vs. `9.7%`), whereas a tall prefix (`112×448`) selectively drives vertical drift $+\Delta y$ ($p=0.0108$) and $y$-overflow (`35.5%` vs. `21.9%`).
   - Alphabetic label counterbalancing (`Image A / Image B`) reproduces an even sharper collapse ($\Delta y$ $p=1.0\times 10^{-5}$), ruling out numeral-label artifacts.
3. **Training-Free Isolated-Proposal Selection (`IPS` & Unified `Hybrid-IPS`)**:
   - Generates candidate boxes strictly on the **isolated target image** (zero prefix context $\implies$ zero prefix coordinate drift) and invokes the frozen multi-image MLLM solely for discrete SoM candidate-ID selection.
   - **MIG-Bench `multi_view` ($n=32$ unique pairs, BF16)**: `Joint` **0.0%** $\to$ `Target-First` **6.3%** $\to$ `Text-Bridge` **34.4%** $\to$ **`IPS` 40.6% Acc@0.5 / 0.368 mIoU** (`Rec@0.5 = 56.3%`, `SelAcc | Rec = 72.2%`), lifting View-1 mirror stability from `0.139` to **`0.861–0.882` Self-IoU**.
   - **MIG-Bench `refer_grounding` ($n=24$ unique pairs, NF4 T4)**: `Joint` **0.0%** $\to$ `Text-Bridge` **54.2%** $\to$ **`Hybrid-IPS` 66.7% Acc@0.5 / 0.638 mIoU** (`Rec@0.5 = 91.7%`, `SelAcc | Rec = 72.7%`, `37.5%` single-candidate bypass).

---

## Repository Structure

```text
prefix-spatial-drift-ips/
├── paper/                              # Official CVPR 2026 LaTeX source & compiled PDF
│   ├── main.pdf                        # Compiled CVPR 2026 camera-ready PDF
│   ├── main.tex / main.bib / cvpr.sty  # Official CVPR 2026 author kit
│   ├── sec/                            # Modular paper sections (0_abstract .. 6_discussion)
│   ├── figures/                        # Publication-grade PDF & PNG figures
│   └── scripts/generate_cvpr_figures.py
├── scripts/                            # Complete reproducible experiment & audit scripts
│   ├── run_mig_pilot.py                # Stage 1: MIG-Bench 4-task diagnosis & TL-VAM
│   ├── run_cross_family_discriminating.py # Stage 2 Run 1: 4-model / 3-arch double dissociation + SoM
│   ├── run_wide_vs_tall_causal.py      # Stage 2 Run 2: Equal-token wide (448x112) vs tall (112x448)
│   ├── run_ips_bf16.py                 # Stage 2 Run 3: BF16 Route A (IPS) on multi_view & refer_grounding
│   ├── run_stage3_hybrid_ips.py        # Stage 3: Image A/B label control + Unified Hybrid-IPS + latency
│   ├── verify_paper_tables.py          # Zero-GPU audit: recomputes all Table 1-3 metrics & p-values
│   └── generate_summary_figures.py     # Summary report figures
├── results/                            # Verified raw JSON / JSONL prediction logs
│   ├── pilot1/                         # Stage 1 MIG-Bench logs (results.json, predictions.jsonl)
│   ├── discriminating/                 # Stage 2 Run 1: Qwen2.5-VL & GLM-4.1V (32 fresh targets)
│   ├── stage2/                         # Stage 2: InternVL3, Migician, Wide-vs-Tall, IPS
│   └── stage3/                         # Stage 3: Image A/B control, Hybrid-IPS, qualitative cases
├── docs/                               # Research report, proposal, audit & summary
└── requirements.txt
```

---

## Quick Reproduction

### 1. Zero-GPU Verification: Recompute All Paper Tables & Regenerate All 5 CVPR Figures (<10s)
```bash
pip install -r requirements.txt
python scripts/verify_paper_tables.py
python paper/scripts/generate_cvpr_figures.py
```

### 2. Re-Run GPU Experiments (Single GPU: Colab L4 or T4)
```bash
# Stage 1: MIG-Bench 4-subtask exploratory diagnosis + TL-VAM
python scripts/run_mig_pilot.py

# Stage 2 Run 1: Cross-family double dissociation across 4 models / 3 independent architectures
python scripts/run_cross_family_discriminating.py --model qwen25vl  # or glm41v / internvl3 / migician

# Stage 2 Run 2: Equal-token wide (448x112) vs tall (112x448) causal bleed test
python scripts/run_wide_vs_tall_causal.py --model qwen25vl

# Stage 2 Run 3: BF16 Route A (IPS) on multi_view (n=32) & refer_grounding (n=24)
python scripts/run_ips_bf16.py --task multi_view --out outputs/run3a_multiview_ips.json

# Stage 3: Label counterbalancing (Image A/B) + Unified Hybrid-IPS + latency profiling
python scripts/run_stage3_hybrid_ips.py
```

### 3. Compile CVPR 2026 Paper Locally
```bash
cd paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

---

## Key Results Summary

| Benchmark / Experiment | Model / Setting | Joint `[Ref,Tgt]` | Target-First | Text-Bridge | **IPS / Hybrid-IPS (Ours)** |
|---|---|---:|---:|---:|---:|
| `multi_view` ($n=32$, BF16) | Qwen2.5-VL-7B + GDINO | 0.0% / 0.121 | 6.3% / 0.161 | 34.4% / 0.325 | **40.6% / 0.368** |
| `multi_view` Mirror Self-IoU | Qwen2.5-VL-7B + GDINO | 0.139 | -- | -- | **0.861 (BF16) / 0.882 (NF4)** |
| `refer_grounding` ($n=24$, NF4) | Qwen2.5-VL-7B + GDINO | 0.0% / 0.072 | 29.2% / 0.267 | 54.2% / 0.497 | **66.7% / 0.638** |

---

## Citation

```bibtex
@misc{liu2026prefixdrift,
  title  = {Recognition Intact, Coordinates Corrupted: Prefix-Induced Axis-Specific Spatial Drift in Multi-Image MLLMs and Training-Free Isolated-Proposal Selection},
  author = {Yichen Liu},
  year   = {2026},
  howpublished = {Information Retrieval and Artificial Intelligence Course Project},
  url    = {https://github.com/EchoJohn/prefix-spatial-drift-ips}
}
```
