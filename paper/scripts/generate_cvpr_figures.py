"""Generate 5 publication-grade CVPR 2026 PDF+PNG figures directly from verified experiment logs."""

import json
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA_ROOT = (REPO_ROOT / "results") if (REPO_ROOT / "results" / "discriminating").exists() else (REPO_ROOT / "idea-stage" / "mig_pilot")
PILOT1_ROOT = (DATA_ROOT / "pilot1") if (DATA_ROOT / "pilot1" / "results.json").exists() else DATA_ROOT
FIG_DIR = REPO_ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Publication-grade CVPR styling (clean serif/sans-serif, vector PDFs, high contrast)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "axes.facecolor": "#ffffff",
    "figure.facecolor": "#ffffff",
    "axes.grid": True,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.65,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 8.3,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe academic palette
C_BLUE = "#1d4ed8"
C_RED = "#dc2626"
C_TEAL = "#0f766e"
C_AMBER = "#d97706"
C_PURPLE = "#6d28d9"
C_SLATE = "#64748b"
C_LIGHT_RED = "#fca5a5"
C_LIGHT_TEAL = "#5eead4"

# Load ALL verified logs
p1 = json.loads((PILOT1_ROOT / "results.json").read_text(encoding="utf-8"))
qwen_d = json.loads((DATA_ROOT / "discriminating" / "qwen_disc_summary.json").read_text(encoding="utf-8"))
glm_d = json.loads((DATA_ROOT / "discriminating" / "glm_disc_summary.json").read_text(encoding="utf-8"))
cf_stats = json.loads((DATA_ROOT / "discriminating" / "cross_family_stats.json").read_text(encoding="utf-8"))
mig_d = json.loads((DATA_ROOT / "stage2" / "migician_summary.json").read_text(encoding="utf-8"))
ivl_d = json.loads((DATA_ROOT / "stage2" / "internvl3_summary.json").read_text(encoding="utf-8"))
wt_d = json.loads((DATA_ROOT / "stage2" / "qwen_wide_vs_tall.json").read_text(encoding="utf-8"))
mv_ips = json.loads((DATA_ROOT / "stage2" / "run3a_multiview_ips.json").read_text(encoding="utf-8"))
rg_ips = json.loads((DATA_ROOT / "stage2" / "run3b_refer_ips.json").read_text(encoding="utf-8"))
ab_ctrl = json.loads((DATA_ROOT / "stage3" / "label_ab_control.json").read_text(encoding="utf-8"))
s3_mv = json.loads((DATA_ROOT / "stage3" / "stage3_hybrid_multiview.json").read_text(encoding="utf-8"))
s3_rg = json.loads((DATA_ROOT / "stage3" / "stage3_hybrid_refer.json").read_text(encoding="utf-8"))


def save_both(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=240, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def load_per_sample_dy(jsonl_path: pathlib.Path, cond_name: str):
    rows = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    c0_map = {r["sample_id"]: r for r in rows if r["condition"] == "C0_target_only"}
    dys = []
    for r in rows:
        if r["condition"] != cond_name:
            continue
        c0 = c0_map.get(r["sample_id"])
        if not c0:
            continue
        if "norm_unclipped" in r and r["norm_unclipped"] is not None and c0.get("norm_unclipped") is not None:
            b, b0 = r["norm_unclipped"], c0["norm_unclipped"]
        elif r.get("raw_nums") is not None and c0.get("raw_nums") is not None:
            tw, th = r["tgt_size"]
            b = [min(r["raw_nums"][0], r["raw_nums"][2]) / tw, min(r["raw_nums"][1], r["raw_nums"][3]) / th,
                 max(r["raw_nums"][0], r["raw_nums"][2]) / tw, max(r["raw_nums"][1], r["raw_nums"][3]) / th]
            b0 = [min(c0["raw_nums"][0], c0["raw_nums"][2]) / tw, min(c0["raw_nums"][1], c0["raw_nums"][3]) / th,
                  max(c0["raw_nums"][0], c0["raw_nums"][2]) / tw, max(c0["raw_nums"][1], c0["raw_nums"][3]) / th]
        else:
            continue
        dys.append(0.5 * (b[1] + b[3]) - 0.5 * (b0[1] + b0[3]))
    return np.array(dys, dtype=float)


def boot_err(arr, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    means = [np.mean(rng.choice(arr, size=len(arr), replace=True)) for _ in range(n_boot)]
    m = float(np.mean(arr))
    return m, m - float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)) - m


# ============================================================
# FIGURE 1: Teaser (Pilot 1 MIG-Bench Diagnosis & Routing Gap)
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.55))

gg = p1["tasks"]["group_grounding"]
gg_u = p1["tasks"]["exp5_unconstrained_and_bridge"]["group_grounding_unconstrained"]
labels1 = ["Single\nOracle", "Joint\nExplicit", "Target\nSlot 1", "Target\nSlot 4", "TL-VAM\n(Decode)", "Joint\nUnconstr.", "Route→\nIsolate"]
acc1 = [
    gg["C0_single_oracle"]["acc_at_0.5"] * 100,
    gg["C1_joint_explicit"]["acc_at_0.5"] * 100,
    gg["C2_joint_slot1"]["acc_at_0.5"] * 100,
    gg["C3_joint_slot4"]["acc_at_0.5"] * 100,
    gg["C5_tl_vam_decode"]["acc_at_0.5"] * 100,
    gg_u["joint_unconstrained"]["joint_acc_at_0.5"] * 100,
    gg_u["route_then_isolate"]["joint_acc_at_0.5"] * 100,
]
miou1 = [
    gg["C0_single_oracle"]["mean_iou"] * 100,
    gg["C1_joint_explicit"]["mean_iou"] * 100,
    gg["C2_joint_slot1"]["mean_iou"] * 100,
    gg["C3_joint_slot4"]["mean_iou"] * 100,
    gg["C5_tl_vam_decode"]["mean_iou"] * 100,
    gg_u["joint_unconstrained"]["joint_mean_iou"] * 100,
    gg_u["route_then_isolate"]["joint_mean_iou"] * 100,
]
x = np.arange(len(labels1))
w = 0.36
b1 = ax1.bar(x - w / 2, acc1, w, label="Acc@0.5 (%)", color=C_BLUE)
b2 = ax1.bar(x + w / 2, miou1, w, label="mIoU (×100)", color=C_TEAL, alpha=0.85)
for bar in b1:
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
ax1.axvline(4.5, color="#94a3b8", linestyle=":", linewidth=1.1)
ax1.text(2.0, 56.5, "Oracle Target ID", ha="center", fontsize=8.0, color="#475569", style="italic")
ax1.text(5.5, 56.5, "Unconstrained\n(87.5% Img Acc)", ha="center", fontsize=7.8, color="#475569", style="italic")
ax1.set_xticks(x)
ax1.set_xticklabels(labels1, fontsize=7.9)
ax1.set_ylim(0, 68)
ax1.set_ylabel("Score (%)")
ax1.set_title("(a) group_grounding (n=24): Routing Intact, Boxes Collapse", fontweight="bold", pad=6)
ax1.legend(frameon=False, loc="upper left", ncol=2, fontsize=8.0)

co = p1["tasks"]["common_object"]
rg = p1["tasks"]["refer_grounding"]
mv = p1["tasks"]["multi_view"]
tasks2 = ["common_object\n(n=20)", "refer_grounding\n(n=24)", "multi_view\n(n=19 dedup)"]
orig2 = [co["CO_orig_slot4"]["acc_at_0.5"] * 100, rg["RG_orig_slot2"]["acc_at_0.5"] * 100, mv["MV_orig_slot2"]["acc_at_0.5"] * 100]
slot1_2 = [co["CO_target_first_slot1"]["acc_at_0.5"] * 100, rg["RG_target_first_slot1"]["acc_at_0.5"] * 100, mv["MV_target_first_slot1"]["acc_at_0.5"] * 100]
tl2 = [co["CO_tl_vam_decode"]["acc_at_0.5"] * 100, rg["RG_tl_vam_decode"]["acc_at_0.5"] * 100, mv["MV_tl_vam_decode"]["acc_at_0.5"] * 100]
sb2 = [co["CO_semantic_bridge_48tok"]["acc_at_0.5"] * 100, rg["RG_semantic_bridge"]["acc_at_0.5"] * 100, mv["MV_semantic_bridge"]["acc_at_0.5"] * 100]

xr = np.arange(len(tasks2))
wr = 0.19
br1 = ax2.bar(xr - 1.5 * wr, orig2, wr, label="Joint (Target Last)", color=C_RED)
br2 = ax2.bar(xr - 0.5 * wr, slot1_2, wr, label="Target-First (Slot 1)", color=C_AMBER)
br3 = ax2.bar(xr + 0.5 * wr, tl2, wr, label="TL-VAM (Decode Mask)", color=C_SLATE)
br4 = ax2.bar(xr + 1.5 * wr, sb2, wr, label="Text-Bridge (Isolated)", color=C_TEAL)
for bars in (br1, br2, br4):
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
ax2.set_xticks(xr)
ax2.set_xticklabels(tasks2, fontsize=8.4)
ax2.set_ylim(0, 96)
ax2.set_ylabel("Acc@0.5 (%)")
ax2.set_title("(b) Cross-Image Tasks: Order Asymmetry & Failed Naive Fixes", fontweight="bold", pad=6)
ax2.legend(frameon=False, loc="upper right", fontsize=7.8)

fig.tight_layout(w_pad=1.6)
save_both(fig, "fig1_pilot1_migbench")


# ============================================================
# FIGURE 2: 4-Model / 3-Architecture Double Dissociation + dy with 95% CIs
# ============================================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.6, 6.2), gridspec_kw={"height_ratios": [1.1, 1.05]})

models_info = [
    ("Qwen2.5-VL-7B\n(Qwen-ViT · Pixel)", qwen_d["free_box"], qwen_d["som_selection"], DATA_ROOT / "discriminating" / "qwen_disc_recs.jsonl"),
    ("GLM-4.1V-9B\n(AimV2+GLM4 · [0,1000])", glm_d["free_box"], glm_d["som_selection_v2"], DATA_ROOT / "discriminating" / "glm_disc_recs.jsonl"),
    ("InternVL3-8B\n(InternViT Tiled · No MRoPE)", ivl_d["free_box"], ivl_d["som_selection"], DATA_ROOT / "stage2" / "internvl3_recs.jsonl"),
    ("Migician-7B\n(630K Multi-Img SFT)", mig_d["free_box"], mig_d["som_selection"], DATA_ROOT / "stage2" / "migician_recs.jsonl"),
]

xm = np.arange(len(models_info))
wm = 0.19
c0_acc = [m[1]["C0_target_only"]["acc_at_0.5"] * 100 for m in models_info]
c2_acc = [m[1]["C2_large_prefix"]["acc_at_0.5"] * 100 for m in models_info]
c3_acc = [m[1]["C3_large_suffix"]["acc_at_0.5"] * 100 for m in models_info]
c2_som = [m[2]["C2_large_prefix"]["sel_acc"] * 100 for m in models_info]

b_c0 = ax1.bar(xm - 1.5 * wm, c0_acc, wm, label="Free-Box C0 (Target Only)", color=C_BLUE)
b_c2 = ax1.bar(xm - 0.5 * wm, c2_acc, wm, label="Free-Box C2 (Large Prefix)", color=C_RED)
b_c3 = ax1.bar(xm + 0.5 * wm, c3_acc, wm, label="Free-Box C3 (Large Suffix)", color=C_AMBER)
b_sm = ax1.bar(xm + 1.5 * wm, c2_som, wm, label="Discrete SoM [1..4] (Exact Same C2 Prefix)", color=C_TEAL)

for bars in (b_c0, b_c2, b_c3, b_sm):
    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold")

ax1.set_xticks(xm)
ax1.set_xticklabels([m[0] for m in models_info], fontsize=8.6)
ax1.set_ylim(0, 108)
ax1.set_ylabel("Accuracy (%)")
ax1.set_title("(a) Double Dissociation (n=32 Fresh Disjoint Targets): Free-Box Drops Under C2 Prefix While SoM Selection Stays Intact", fontweight="bold", pad=6)
ax1.legend(frameon=False, ncol=2, loc="upper center", fontsize=8.2)

# Bottom panel: Unclipped dy with bootstrap 95% CIs
wd = 0.24
for ci, (cname, clabel, col, shift) in enumerate([
    ("C1_small_prefix", "C1: Small Prefix (112px)", "#f59e0b", -wd),
    ("C2_large_prefix", "C2: Large Prefix (448px)", C_RED, 0.0),
    ("C3_large_suffix", "C3: Large Suffix (448px)", C_TEAL, wd),
]):
    means, lo_errs, hi_errs = [], [], []
    for m in models_info:
        arr = load_per_sample_dy(m[3], cname)
        mean_v, lo_e, hi_e = boot_err(arr)
        means.append(mean_v)
        lo_errs.append(lo_e)
        hi_errs.append(hi_e)
    bars = ax2.bar(xm + shift, means, wd, yerr=[lo_errs, hi_errs], capsize=3, error_kw={"elinewidth": 1.0, "ecolor": "#334155"}, label=clabel, color=col, alpha=0.92)
    for bar, mv_val, hi_e, lo_e in zip(bars, means, hi_errs, lo_errs):
        y_pos = mv_val + hi_e + 0.006 if mv_val >= 0 else mv_val - lo_e - 0.006
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            y_pos,
            f"{mv_val:+.3f}",
            ha="center",
            va="bottom" if mv_val >= 0 else "top",
            fontsize=7.6,
            fontweight="bold",
            color="#1e293b",
        )

ax2.axhline(0, color="#334155", linewidth=0.95)
p_annots = [
    f"C2 vs C3: p={cf_stats['Qwen2.5-VL-7B']['dy_C2_minus_C3_wilcoxon_p']:.1e}",
    f"C2 vs C3: p={cf_stats['GLM-4.1V-9B']['dy_C2_minus_C3_wilcoxon_p']:.1e}",
    f"C2 vs C3: p={ivl_d['stats']['dy_C2_minus_C3_p']:.1e}",
    f"C2 vs C0: p={mig_d['stats']['dy_C2_minus_C0_p']:.3f}",
]
for idx, txt in enumerate(p_annots):
    ax2.text(idx, 0.258, txt, ha="center", va="top", fontsize=7.8, color="#334155",
             bbox=dict(boxstyle="round,pad=0.22", fc="#f8fafc", ec="#cbd5e1", lw=0.8))

ax2.set_xticks(xm)
ax2.set_xticklabels([m[0].split("\n")[0] for m in models_info], fontsize=8.8, fontweight="bold")
ax2.set_ylim(-0.145, 0.272)
ax2.set_ylabel("Unclipped Vertical Drift Δy (vs. C0)")
ax2.set_title("(b) Monotonic Downward Coordinate Drift (+Δy) Across Families & Suffix Reversal (Error Bars: Bootstrap 95% CI)", fontweight="bold", pad=6)
ax2.legend(frameon=False, ncol=3, loc="lower right", fontsize=8.1)

fig.tight_layout(h_pad=1.4)
save_both(fig, "fig2_cross_family")


# ============================================================
# FIGURE 3: Equal-Token Wide vs Tall Axis Bleed + Label A/B Control
# ============================================================
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.5, 3.35), gridspec_kw={"width_ratios": [1.05, 1.05, 1.05]})
ws = wt_d["summary"]["C4_wide_448x112"]
ts = wt_d["summary"]["C5_tall_112x448"]
st = wt_d["tall_vs_wide_stats"]

cats = ["Wide Prefix\n448×112\n(316.5 tok)", "Tall Prefix\n112×448\n(316.5 tok)"]
xw = np.arange(2)
bw = 0.30

b_dx = ax1.bar(xw - bw / 2, [ws["unclipped_mean_dx_vs_C0"], ts["unclipped_mean_dx_vs_C0"]], bw, label="Horizontal +Δx", color=C_AMBER)
b_dy = ax1.bar(xw + bw / 2, [ws["unclipped_mean_dy_vs_C0"], ts["unclipped_mean_dy_vs_C0"]], bw, label="Vertical +Δy", color=C_PURPLE)
for bars in (b_dx, b_dy):
    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"+{h:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
ax1.set_xticks(xw)
ax1.set_xticklabels(cats, fontsize=8.3)
ax1.set_ylim(0, 0.195)
ax1.set_ylabel("Unclipped Center Drift (vs. C0)")
ax1.set_title("(a) Axis-Specific Drift\n(Δx p=0.0053, Δy p=0.0108)", fontweight="bold", fontsize=9.2)
ax1.legend(frameon=False, loc="upper left", fontsize=7.9)

b_ox = ax2.bar(xw - bw / 2, [ws["overflow_x_rate"] * 100, ts["overflow_x_rate"] * 100], bw, label="x-Overflow (x2>W)", color=C_AMBER)
b_oy = ax2.bar(xw + bw / 2, [ws["overflow_y_rate"] * 100, ts["overflow_y_rate"] * 100], bw, label="y-Overflow (y2>H)", color=C_PURPLE)
for bars in (b_ox, b_oy):
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
ax2.set_xticks(xw)
ax2.set_xticklabels(cats, fontsize=8.3)
ax2.set_ylim(0, 44)
ax2.set_ylabel("Raw Out-of-Bounds Rate (%)")
ax2.set_title("(b) Axis Overflow Inversion\n(Identical 316.5 Tokens)", fontweight="bold", fontsize=9.2)
ax2.legend(frameon=False, loc="upper left", fontsize=7.9)

# Panel (c): Label Counterbalancing Control (Image 1/2 vs Image A/B)
ab_s = ab_ctrl["summary"]
x_ab = np.arange(2)
acc_12 = [qwen_d["free_box"]["C2_large_prefix"]["acc_at_0.5"] * 100, qwen_d["free_box"]["C3_large_suffix"]["acc_at_0.5"] * 100]
acc_ab = [ab_s["C2_large_prefix_AB"]["acc_at_0.5"] * 100, ab_s["C3_large_suffix_AB"]["acc_at_0.5"] * 100]
b_12 = ax3.bar(x_ab - bw / 2, acc_12, bw, label="Labels: Image 1 / 2", color=C_BLUE)
b_ab = ax3.bar(x_ab + bw / 2, acc_ab, bw, label="Labels: Image A / B", color=C_TEAL)
for bars in (b_12, b_ab):
    for bar in bars:
        h = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
ax3.set_xticks(x_ab)
ax3.set_xticklabels(["C2: Large Prefix\n(Target 2nd)", "C3: Large Suffix\n(Target 1st)"], fontsize=8.3)
ax3.set_ylim(0, 62)
ax3.set_ylabel("Acc@0.5 (%)")
ax3.set_title("(c) Label Control (A/B vs. 1/2)\n(C2 vs C3 Δy p=1.0e-5)", fontweight="bold", fontsize=9.2)
ax3.legend(frameon=False, loc="upper left", fontsize=7.9)

fig.tight_layout(w_pad=1.4)
save_both(fig, "fig3_axis_bleed")


# ============================================================
# FIGURE 4: Route A IPS & Hybrid-IPS Evaluation + Mirror Stability
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.65))

# Left: Head-to-head Acc@0.5 across both BF16 (Stage 2) and NF4 Unified Hybrid-IPS (Stage 3)
cats4 = ["Joint\n[Ref,Tgt]", "Target-First\n[Tgt,Ref]", "Text-Bridge\n(Iso VLM)", "IPS / Hybrid-IPS\n(Ours, 0-Train)"]
mv_bf16 = [
    mv_ips["summary"]["Joint"]["acc_at_0.5"] * 100,
    mv_ips["summary"]["Target_First"]["acc_at_0.5"] * 100,
    mv_ips["summary"]["Text_Bridge"]["acc_at_0.5"] * 100,
    mv_ips["summary"]["IPS_Ours"]["acc_at_0.5"] * 100,
]
rg_nf4 = [
    s3_rg["summary"]["Joint"]["acc_at_0.5"] * 100,
    s3_rg["summary"]["Target_First"]["acc_at_0.5"] * 100,
    s3_rg["summary"]["Text_Bridge"]["acc_at_0.5"] * 100,
    s3_rg["summary"]["Hybrid_IPS"]["acc_at_0.5"] * 100,
]
x4 = np.arange(len(cats4))
w4 = 0.34
bm = ax1.bar(x4 - w4 / 2, mv_bf16, w4, label="multi_view (n=32, BF16 IPS)", color=C_BLUE)
br = ax1.bar(x4 + w4 / 2, rg_nf4, w4, label="refer_grounding (n=24, Hybrid-IPS)", color=C_TEAL)
for bars in (bm, br):
    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
ax1.set_xticks(x4)
ax1.set_xticklabels(cats4, fontsize=8.2)
ax1.set_ylim(0, 82)
ax1.set_ylabel("Acc@0.5 (%)")
ax1.set_title("(a) Zero-Training IPS & Hybrid-IPS vs. Baselines", fontweight="bold", pad=6)
ax1.legend(frameon=False, loc="upper left", fontsize=8.0)

# Right: Error Decomposition & Cross-View Mirror Stability
decomp_mv = mv_ips["summary"]["IPS_decomposition"]
decomp_s3 = s3_mv["summary"]["Hybrid_mirror"]
cats_r = [
    "MV Rec@0.5\n(GDINO)",
    "MV SelAcc\n| Recalled",
    "RG Rec@0.5\n(Hybrid)",
    "RG SelAcc\n| Recalled",
    "Mirror\nSelf-IoU\n(Hybrid)",
    "Mirror\nSelf-IoU\n(Joint)",
]
vals_r = [
    decomp_mv["proposal_recall_at_0.5"] * 100,
    decomp_mv["sel_acc_given_recalled"] * 100,
    s3_rg["summary"]["Hybrid_decomposition"]["hybrid_recall_at_0.5"] * 100,
    s3_rg["summary"]["Hybrid_decomposition"]["sel_acc_given_recalled"] * 100,
    decomp_s3["mean_self_iou"] * 100,
    p1["tasks"]["multi_view"]["mirror_geometry_stats"]["mean_self_iou"] * 100,
]
cols_r = [C_AMBER, C_BLUE, C_AMBER, C_BLUE, C_TEAL, C_RED]
xr5 = np.arange(len(cats_r))
b_dec = ax2.bar(xr5, vals_r, 0.56, color=cols_r)
for bar in b_dec:
    h = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
ax2.set_xticks(xr5)
ax2.set_xticklabels(cats_r, fontsize=7.6)
ax2.set_ylim(0, 106)
ax2.set_ylabel("Rate / Self-IoU (×100)")
ax2.set_title("(b) Recall-Selection Decomposition & View-1 Mirror Stability", fontweight="bold", pad=6)

fig.tight_layout(w_pad=1.6)
save_both(fig, "fig4_ips_eval")


# ============================================================
# FIGURE 5: Real Qualitative Cross-View Examples (MIG-Bench multi_view)
# ============================================================
qual_dir = DATA_ROOT / "stage3" / "qualitative"
fig, axes = plt.subplots(2, 3, figsize=(10.2, 5.2))

case_titles = [
    ("Case 1 (Kitchen Fisheye)", "mv_case0"),
    ("Case 2 (Basketball Court — Raw y-Overflow)", "mv_case1"),
]

for row_idx, (label, prefix) in enumerate(case_titles):
    meta = json.loads((qual_dir / f"{prefix}_meta.json").read_text(encoding="utf-8"))
    ref_im = Image.open(qual_dir / f"{prefix}_ref.png").convert("RGB")
    tgt_im = Image.open(qual_dir / f"{prefix}_tgt.png").convert("RGB")
    som_im = Image.open(qual_dir / f"{prefix}_som.png").convert("RGB")

    # Col 0: Reference View 1
    axes[row_idx, 0].imshow(ref_im)
    axes[row_idx, 0].set_title(f"{label}\nView 1 (Reference Query)", fontsize=8.8, fontweight="bold")
    axes[row_idx, 0].axis("off")

    # Col 1: Target View 2 with GT (green solid) vs Joint (red dashed, showing drift/overflow!)
    ax_c = axes[row_idx, 1]
    ax_c.imshow(tgt_im)
    w_im, h_im = tgt_im.size
    gt = meta["gt_box"]
    jb = meta["joint"]["box"]
    j_raw = meta["joint"]["raw_norm"]
    ax_c.add_patch(patches.Rectangle((gt[0]*w_im, gt[1]*h_im), (gt[2]-gt[0])*w_im, (gt[3]-gt[1])*h_im,
                                     linewidth=2.2, edgecolor="#22c55e", facecolor="none", label="Ground Truth"))
    if jb:
        ax_c.add_patch(patches.Rectangle((jb[0]*w_im, jb[1]*h_im), (jb[2]-jb[0])*w_im, (jb[3]-jb[1])*h_im,
                                         linewidth=2.2, edgecolor="#ef4444", linestyle="--", facecolor="none", label="Joint [Ref,Tgt]"))
    ov_txt = f" (raw y2={j_raw[3]:.2f}>1.0!)" if meta["joint"]["ov_y"] else ""
    ax_c.set_title(f"Joint [Ref,Tgt]: IoU={meta['joint']['iou']:.2f}{ov_txt}\n(Green=GT, Red Dashed=Joint)", fontsize=8.4, fontweight="bold", color="#991b1b")
    ax_c.axis("off")

    # Col 2: Isolated SoM Proposals + Hybrid-IPS Selected Box
    ax_s = axes[row_idx, 2]
    ax_s.imshow(som_im)
    hb = meta["hybrid_ips"]["box"]
    if hb:
        ax_s.add_patch(patches.Rectangle((hb[0]*w_im, hb[1]*h_im), (hb[2]-hb[0])*w_im, (hb[3]-hb[1])*h_im,
                                         linewidth=2.6, edgecolor="#facc15", linestyle="-", facecolor="none"))
    ax_s.set_title(
        f"Hybrid-IPS: Selects #{meta['hybrid_ips']['sel_id']} → IoU={meta['hybrid_ips']['iou']:.2f}\n"
        f"(Mirror Self-IoU={meta['hybrid_ips']['mirror']['self_iou']:.2f}, Gold=Selected)",
        fontsize=8.4, fontweight="bold", color="#0f766e",
    )
    ax_s.axis("off")

fig.tight_layout(h_pad=0.9, w_pad=0.6)
save_both(fig, "fig5_qualitative")

print("Generated 5 CVPR PDF+PNG figures in:", FIG_DIR)
for p in sorted(FIG_DIR.glob("*.pdf")):
    print(" ", p.name, p.stat().st_size, "bytes")
