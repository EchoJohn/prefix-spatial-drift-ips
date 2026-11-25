# Research Proposal: Recognition Intact, Coordinates Corrupted — Prefix-Induced Spatial Drift in Multi-Image MLLMs and Isolated-Proposal Selection

**Date**: 2026-11-25  
**Status**: Pilot-Validated Across Two Independent Model Families (Qwen2.5-VL-7B & GLM-4.1V-9B) + Independent Cross-Family Audited (GPT-6-Astra)  
**Target Venues**: CVPR / ICCV / NeurIPS / ACL / EMNLP  

---

## Problem Anchor
- **Bottom-line problem**: Native-grounding Multimodal LLMs suffer severe bounding-box coordinate degradation in multi-image and cross-view visual grounding even when target-image selection and instance-level visual recognition remain intact.
- **Must-solve bottleneck**: Placing preceding context images before a target image induces a systematic, prefix-size-dependent downward vertical coordinate drift (`+dy`) and localization drop across independent MLLM architectures, whereas discrete candidate selection over the exact same target and prefix remains largely unaffected.
- **Non-goals**: Building a new massive multi-image pretraining dataset, training >10B models from scratch, stacking multiple verification/reranker agents, or making generic multi-image QA claims without spatial coordinate evaluation.
- **Constraints**: Graduate-student compute budget (Colab Pro L4/A100 or 1–2 consumer GPUs, <= 30 GPU-hours for full paper experiments), reproducible public benchmarks (MIG-Bench, MC-Bench, ReasonMatch/MRVG/FineCops-Ref), single sharp dominant contribution.
- **Success condition**: Establish a causally verified, cross-family double dissociation between *instance recognition* and *spatial coordinate readout* under multi-image context, and demonstrate that a minimal, training-free **Isolated-Proposal Selection (Route A)** framework eliminates prefix-induced coordinate drift while preserving visual cross-image matching (explicitly decomposing proposal recall, conditional selection accuracy, end-to-end grounding, and latency).

---

## Method Thesis
- **One-sentence thesis**: In multi-image MLLMs, multi-image context corrupts *free-form spatial coordinate readout* (via prefix-induced downward coordinate drift) far more severely than *discrete instance recognition*; decoupling the two via **isolated single-image box proposal** followed by **multi-image discrete candidate-ID selection** (Route A) restores uncorrupted target-frame coordinates without sacrificing visual reference matching or requiring any retraining.
- **Why this is the smallest adequate intervention**:
  - Pilot 1 showed that naive single-pass decode-only visual attention masking (`TL-VAM`) does not repair multi-image localization degradation on `group_grounding` (0.258 vs 0.292 mIoU), and explicit pixel-bound prompting (`explicit_size`) fails to stop out-of-bounds overflow.
  - Pilot 1 also showed that pure text-bridge decoupling (`Semantic-Bridge`) dramatically outperforms joint multi-image grounding on single-instance reference tasks (`refer_grounding`: 4.2% -> 83.3% Acc@0.5; `group_grounding` unconstrained: 16.7% -> 41.7%), yet remains weak (`25.0%` Acc@0.5) on cluttered cross-view scenes (`multi_view`) where brief text descriptions struggle to disambiguate multiple similar instances.
  - Cross-Family Discriminating Pilot 2 (`n=32` fresh, strictly path-disjoint targets, equal 64-token budget) proved that under a large irrelevant prefix (`C2_large_prefix`), **fixed-candidate discrete selection (SoM `[1..4]`) stays intact in BOTH independent model families** (`Qwen2.5-VL-7B`: 59.4% -> 68.8%; `GLM-4.1V-9B`: 78.1% -> 75.0%) while **free-box grounding degrades significantly in BOTH** (`Qwen2.5-VL-7B`: 65.6% -> 18.8%, $p=1.8\times 10^{-5}$; `GLM-4.1V-9B`: 78.1% -> 65.6%, $p=0.043$) with a highly significant downward vertical drift (`Qwen`: $+0.125$, $p=8.0\times 10^{-4}$; `GLM`: $+0.063$, $p=0.0051$; vs suffix `C3`: $p=7.5\times 10^{-8}$ and $p=1.1\times 10^{-4}$).
- **Why Route B (training-based prefix-invariant LoRA) is intentionally deferred**:
  - Per independent cross-family audit (`refine-logs/round-0-independent-review.md`), jumping straight to LoRA + RoPE resets + multiple invariance losses presupposes an unproven single architectural cause and overlaps heavily with CGC / Back to the Question. Route A directly exploits the verified recognition-vs-readout dissociation with zero training, and cleanly sets up an optional single-objective follow-up if needed later.

---

## Contribution Focus
- **Dominant contribution**:
  1. **Cross-Family Mechanistic Diagnosis of Multi-Image Spatial Readout Collapse**: Controlled double-dissociation protocol (Target-Only vs Small-Prefix vs Large-Prefix vs Large-Suffix, matched token budgets, unclipped coordinate diagnostics, paired Free-Box vs Fixed-Candidate Selection) across independently developed MLLM families (`Qwen2.5-VL`, `GLM-4.1V`, plus `InternVL` / `Migician` in full scale), exposing prefix-size-dependent downward vertical drift (`+dy`) and suffix recovery (`C3`) conditional on preserved instance recognition.
- **Supporting contribution**:
  2. **Minimal Training-Free Remedy — Isolated-Proposal Selection (IPS / Route A)**: Generate clean target-frame candidate boxes strictly on the **isolated target image** (zero prefix drift), overlay compact numbered markers (SoM), and invoke the frozen multi-image MLLM solely for **discrete candidate-ID selection** over `[Reference/Context, Marked-Target]` — preserving visual cross-image evidence that text-only bridges discard while guaranteeing prefix-invariant box coordinates.
- **Explicit non-contributions**: No new pretraining corpus, no multi-agent reflection loops, no extra learned reranker, and no universal claim that isolated proposals guarantee invariant *identity selection* (identity selection stability under support transformations is measured separately).

---

## Proposed Method (Minimal Route A: Isolated-Proposal Selection)

### Complexity Budget
- **Frozen / reused backbone**: Any off-the-shelf multi-image MLLM (e.g., `Qwen2.5-VL-7B`, `GLM-4.1V-9B`, `InternVL2.5/3-8B`, `Migician-7B`) + one off-the-shelf target-isolated box proposer (either the **same frozen VLM** querying target-only candidates / top-K detections, or a frozen lightweight open-vocabulary detector such as `GroundingDINO` / `OWL-v2` on the isolated target image).
- **New trainable components**: **0** (100% training-free).
- **Tempting additions intentionally excluded**: No learned reranker, no extra CoT verification agent, no multi-loss LoRA, no custom attention-head surgery.

### System Overview
```text
Multi-Image Input: {I_1, ..., I_M}, Query Q
        │
        ▼
[Step 1: Target Image Selection (only if target image k* is not specified)]
  Frozen MLLM over {I_1..I_M, Q} ──► target index k*
        │
        ▼
[Step 2: Prefix-Free Isolated Coordinate Proposal on I_{k*} ONLY]
  Proposer(I_{k*}, category/object cue) ──► Clean candidate boxes {b_1, ..., b_K}
  (Zero prefix images => Zero prefix-induced coordinate drift or y-overflow!)
        │
        ▼
[Step 3: Multi-Image Visual-Anchored Discrete Selection]
  Render numbered boxes {1..K} onto I_{k*} ──► Marked Target I'_{k*}
  Frozen MLLM over {Context Images, I'_{k*}, Q} ──► Discrete ID c* ∈ {1..K} (or "None")
        │
        ▼
Output: Box b_{c*} in I_{k*}'s uncorrupted local coordinate frame
```

### Core Mechanism & Evaluation Decomposition
Following `Ma et al. (arXiv:2611.11873)` and our independent audit, we NEVER conflate proposal quality with selection quality. Every experiment decomposes end-to-end grounding into four explicit quantities:
1. **Proposal Recall (`Rec@0.5`)**: Fraction of targets where at least one isolated candidate box achieves $\text{IoU} \ge 0.5$ with GT.
2. **Oracle-Conditioned Selection Accuracy (`SelAcc | Rec`)**: Among covered targets, fraction where the multi-image MLLM selects a candidate ID with $\text{IoU} \ge 0.5$.
3. **End-to-End Grounding (`Acc@0.5`, `mIoU`)** and **Coordinate Stability** (`unclipped dy`, `overflow rate`, `prefix-vs-suffix gap`, `mirror self-IoU`).
4. **Compute & Latency Accounting**: Exact forward passes, input/output tokens, and wall-clock seconds compared against Joint Multi-Image, Target-First, and Text-Bridge baselines.

### Failure Modes and Diagnostics
- **Failure Mode 1 (Proposal Recall Bottleneck)**: Small or unusual objects missed by the isolated proposer cannot be recovered in Step 3.
  - *Diagnostic*: Always report `Rec@0.5` separately; include a fallback to target-isolated single-image free-box VLM when `K=0` or low detector confidence.
- **Failure Mode 2 (SoM Marker Occlusion / Selection Sensitivity)**: Drawing thick boxes or tiny labels can obscure small targets or still suffer mild visual distraction during Step 3.
  - *Diagnostic*: Measure selection accuracy across prefix/suffix/mirror perturbations independently of box geometry; compare transparent thin outlines + corner tags vs crop-grid comparison on small-object subsets.

### Novelty and Positioning Against Closest Prior Work
- **MC-Bench (ICCV 2025)** establishes MLLM image-selection + phrase generation + external detector; **Migician (ACL Findings 2025)** notes weak joint multi-image grounding and text-intermediate loss; **MRVG (arXiv:2504.02876)** matches reference images via textual object profiles; **Back to the Question (arXiv:2611.15039)** shows QA distraction after correct image selection; **Position Bias (CVPR 2025)** shows image-order sensitivity; **VDAHM (EMNLP Findings 2026)** & **FOCUS (AACL 2026)** apply attention/noise isolation.
- **Exact verifiable delta**:
  > *"With target pixels and instance recognition held constant, preceding images induce a reproducible, prefix-size-dependent downward vertical coordinate drift (`+dy`) and localization drop across independently developed MLLM families (`Qwen2.5-VL`, `GLM-4.1V`, etc.), while discrete candidate-ID selection remains intact; decoupling coordinate readout via isolated-target proposals and multi-image discrete visual selection directly eliminates this readout collapse while preserving visual reference evidence that text-only bridges lose."*

---

## Verified Pilot Evidence Ledger (All Artifacts Archived Locally & on Google Drive)
- **Pilot 1 (`Qwen2.5-VL-7B-Instruct`, real MIG-Bench, 4 subtasks, Google Drive `visual_grounding_pilot/`)**:
  - `group_grounding` (n=24 distinct 4-image groups): `C0_single_oracle` **45.8% / 0.460 mIoU** vs `C1_joint_explicit` **20.8% / 0.292** vs `C2_joint_slot1` **33.3% / 0.337** vs `C3_joint_slot4` **16.7% / 0.280** vs `C5_tl_vam_decode` **16.7% / 0.258**.
  - Unconstrained `group_grounding` (Exp 5A, n=24): Joint **16.7% / 0.235** vs Route-then-Isolate **41.7% / 0.420** (on the 20 items both routed identically to the right image: **4/20 vs 10/20**).
  - `refer_grounding` (n=24): Slot 2 **4.2% / 0.074** (47.1% raw `y2 > H` overflow) -> Slot 1 **37.5% / 0.331** (10.5% overflow) -> Semantic-Bridge **83.3% / 0.604**.
  - `common_object` (n=20): Slot 4 **15.0% / 0.272** -> Slot 1 **20.0% / 0.308** -> Semantic-Bridge (48-tok) **30.0% / 0.375**.
  - `multi_view` (19 unique pairs): Slot 2 **0.0% / 0.107** -> Slot 1 **5.0% / 0.145** -> Semantic-Bridge **25.0% / 0.283**; Mirror-View1 off-center (n=12 unique pairs) shows strong horizontal shift correlation $r = +0.759$ (slope $0.484$, mean self-IoU $0.139$).
- **Cross-Family Discriminating Pilot 2 (`n=32` fresh strictly path-disjoint targets, equal 64-token budget, unclipped geometry, Google Drive `visual_grounding_pilot/discriminating/`)**:
  - **Qwen2.5-VL-7B-Instruct** (Qwen ViT + Qwen2.5, pixel coords):
    - Free-Box Acc@0.5 / mIoU / `dy`: `C0` **65.6% / 0.599 / 0.000** → `C1(112px)` **21.9% / 0.261 / +0.103** → `C2(448px)` **18.8% / 0.234 / +0.125** ($p=1.8\times 10^{-5}$ mIoU, $p=8.0\times 10^{-4}$ `dy`) → `C3(suffix)` **40.6% / 0.363 / -0.061** (`C2 vs C3`: $p=0.0016$ mIoU, $p=7.5\times 10^{-8}$ `dy`; `y` overflow drops **38.7% → 10.7%**).
    - Fixed-Candidate SoM Selection Acc (`[1..4]`): `C0` **59.4%** → `C1` **68.8%** → `C2` **68.8%** → `C3` **56.3%** (**ZERO degradation under large prefix!**).
  - **GLM-4.1V-9B-Thinking** (AimV2 + GLM-4, `[0,1000]` normalized coords — 100% independent family!):
    - Free-Box Acc@0.5 / mIoU / `dy`: `C0` **78.1% / 0.681 / 0.000** → `C1(112px)` **78.1% / 0.651 / +0.029** → `C2(448px)` **65.6% / 0.561 / +0.063** ($p=0.043$ mIoU, $p=0.0051$ `dy`) → `C3(suffix)` **71.9% / 0.665 / -0.004** (`C2 vs C3`: $p=1.1\times 10^{-4}$ `dy`, recovers `+0.104` mIoU!).
    - Fixed-Candidate SoM Selection Acc (`[1..4]`): `C0` **78.1%** → `C1` **75.0%** → `C2` **75.0%** → `C3` **78.1%** (**Preserved within 3.1 pp under large prefix!**).
- **Stage-2 Verification Suite (Colab L4, Google Drive `visual_grounding_pilot/stage2/`)**:
  - **Run 1 (`InternVL3-8B-hf` & `Michael4933/Migician` on exact same 32 fresh targets, equal 64-tok budget)**:
    - **InternVL3-8B-hf** (InternViT-300M tiled vision encoder, NO 3D MRoPE, `[0,1000]`): Free-Box `C0` **65.6% / 0.593** → `C2_large_prefix` **46.9% / 0.457** ($-18.8$ pp, mIoU $p=0.00083$; `dy = +0.024`, $p=0.0225$; `C2 vs C3 dy = +0.057`, $p=6.6\times 10^{-5}$), while **Discrete SoM Selection stays 100% INVARIANT across all 4 conditions (`81.25% / 81.25% / 81.25% / 81.25%`)**!
    - **Migician-7B** (630K multi-image grounding SFT specialist): 630K SFT removes the large mIoU collapse (`C0` **56.3% / 0.511** vs `C2` **59.4% / 0.504**, $p=1.0$), **but** at the cost of lower base single-image precision (`0.511` vs `0.593–0.681`), and a statistically significant residual downward drift still survives (`dy = +0.014`, $p=0.0435$; `Tall +0.020` vs `Wide +0.008` at identical 289.5 tokens).
  - **Run 2 (Equal-Token Wide `448×112` vs Tall `112×448` Causal Mechanism Proof on `Qwen2.5-VL-7B`, exact same 316.47 input tokens!)**:
    - `Wide (448×112)`: horizontal drift `dx = +0.049`, `x`-overflow **21.9%**; `dy = +0.081`, `y`-overflow 21.9%.
    - `Tall (112×448)`: horizontal drift `dx = +0.009`, `x`-overflow **9.7%**; **`dy = +0.147`**, `y`-overflow **35.5%**.
    - Paired Wilcoxon (`Tall - Wide`, n=31): **`dy = +0.065` ($p=0.0108$)** and **`dx = -0.053` ($p=0.0053$)** — causally proving **axis-specific 2D spatial-extent bleed** (`W_prev` shifts `x`, `H_prev` shifts `y`), NOT mere 1D token-length distraction!
  - **Run 3 (Minimal Zero-Training Route A `IPS` on 32 unique `multi_view` & 24 unique `refer_grounding` pairs, equal 64-tok budget)**:
    - **`multi_view` (n=32 unique pairs)**: `Joint` **0.0% / 0.121** → `Target-First` **6.3% / 0.161** → `Text-Bridge` **34.4% / 0.325** → **`IPS (Ours)` 40.6% / 0.368** (`Rec@0.5 = 56.3%`, **`SelAcc | Rec = 72.2%`**!). Under `Mirror(View1)`, `IPS` retains **40.6% Acc@0.5 (0.381 mIoU)** with **84.4% identical candidate selection** and **0.861 mean self-IoU** (vs `0.139` for Joint!).
    - **`refer_grounding` (n=24 unique pairs)**: `Joint` **0.0% / 0.035** → `IPS (Ours)` **54.2% / 0.513** (`Rec@0.5 = 87.5%`, `SelAcc | Rec = 61.9%`) vs `Text-Bridge` **75.0% / 0.575** — cleanly identifying the complementary regime (single-instance scenes favor clean text-bridge; cluttered multi-instance cross-view scenes favor visual-anchored `IPS`, motivating unified candidate pooling `{GDINO} ∪ {Isolated VLM}`).
