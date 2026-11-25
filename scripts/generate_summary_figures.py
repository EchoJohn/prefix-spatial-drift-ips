"""Generate 4 publication-grade PNG figures directly from verified experiment JSON files."""

import json
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent
FIG_DIR = ROOT.parent.parent / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean academic styling with CJK font fallback on Windows
plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#fbfcfd",
    "axes.edgecolor": "#cbd5e1",
    "axes.grid": True,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})

# Load ALL verified JSON artifacts from disk
p1 = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
qwen_d = json.loads((ROOT / "discriminating" / "qwen_disc_summary.json").read_text(encoding="utf-8"))
glm_d = json.loads((ROOT / "discriminating" / "glm_disc_summary.json").read_text(encoding="utf-8"))
cf_stats = json.loads((ROOT / "discriminating" / "cross_family_stats.json").read_text(encoding="utf-8"))
mig_d = json.loads((ROOT / "stage2" / "migician_summary.json").read_text(encoding="utf-8"))
ivl_d = json.loads((ROOT / "stage2" / "internvl3_summary.json").read_text(encoding="utf-8"))
wt_d = json.loads((ROOT / "stage2" / "qwen_wide_vs_tall.json").read_text(encoding="utf-8"))
mv_ips = json.loads((ROOT / "stage2" / "run3a_multiview_ips.json").read_text(encoding="utf-8"))
rg_ips = json.loads((ROOT / "stage2" / "run3b_refer_ips.json").read_text(encoding="utf-8"))

C_BLUE = "#2563eb"
C_RED = "#dc2626"
C_TEAL = "#0d9488"
C_AMBER = "#d97706"
C_PURPLE = "#7c3aed"
C_SLATE = "#64748b"


def add_bar_labels(ax, bars, fmt="{:.1f}", dy=1.2, fontsize=8.5):
    for b in bars:
        h = b.get_height()
        y = h + dy if h >= 0 else h - dy - 1.5
        ax.text(
            b.get_x() + b.get_width() / 2,
            y,
            fmt.format(h),
            ha="center",
            va="bottom" if h >= 0 else "top",
            fontsize=fontsize,
            fontweight="bold",
            color="#1e293b",
        )


# ============================================================
# FIGURE 1: Pilot 1 Four-Task Overview on Real MIG-Bench
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=220)

# Left: Group Grounding (Explicit Target & Unconstrained)
gg = p1["tasks"]["group_grounding"]
gg_u = p1["tasks"]["exp5_unconstrained_and_bridge"]["group_grounding_unconstrained"]
labels_l = [
    "Single\nOracle",
    "Joint\nExplicit",
    "Target\nSlot 1",
    "Target\nSlot 4",
    "TL-VAM\n(Decode)",
    "Joint\nUnconstr.",
    "Route→\nIsolate",
]
acc_l = [
    gg["C0_single_oracle"]["acc_at_0.5"] * 100,
    gg["C1_joint_explicit"]["acc_at_0.5"] * 100,
    gg["C2_joint_slot1"]["acc_at_0.5"] * 100,
    gg["C3_joint_slot4"]["acc_at_0.5"] * 100,
    gg["C5_tl_vam_decode"]["acc_at_0.5"] * 100,
    gg_u["joint_unconstrained"]["joint_acc_at_0.5"] * 100,
    gg_u["route_then_isolate"]["joint_acc_at_0.5"] * 100,
]
miou_l = [
    gg["C0_single_oracle"]["mean_iou"] * 100,
    gg["C1_joint_explicit"]["mean_iou"] * 100,
    gg["C2_joint_slot1"]["mean_iou"] * 100,
    gg["C3_joint_slot4"]["mean_iou"] * 100,
    gg["C5_tl_vam_decode"]["mean_iou"] * 100,
    gg_u["joint_unconstrained"]["joint_mean_iou"] * 100,
    gg_u["route_then_isolate"]["joint_mean_iou"] * 100,
]
x = np.arange(len(labels_l))
w = 0.36
b1 = axes[0].bar(x - w / 2, acc_l, w, label="Acc@0.5 (%)", color=C_BLUE, edgecolor="none")
b2 = axes[0].bar(x + w / 2, miou_l, w, label="mIoU (×100)", color=C_TEAL, alpha=0.88)
add_bar_labels(axes[0], b1, "{:.1f}", dy=1.0, fontsize=7.8)
axes[0].axvline(4.5, color="#94a3b8", linestyle=":", linewidth=1.2)
axes[0].text(2.0, 56.0, "指定目标图 (Oracle ID)", ha="center", fontsize=8.5, color="#475569")
axes[0].text(5.5, 56.0, "无约束选图 (87.5%选对)", ha="center", fontsize=8.5, color="#475569")
axes[0].set_xticks(x)
axes[0].set_xticklabels(labels_l, fontsize=8.3)
axes[0].set_ylim(0, 72)
axes[0].set_ylabel("分数 (%)")
axes[0].set_title("(a) group_grounding (n=24 独立图组)", fontsize=11, fontweight="bold", pad=10)
axes[0].legend(frameon=False, loc="upper center", ncol=2, fontsize=8.6)

# Right: Cross-Image Tasks (Common Object, Refer Grounding, Multi-View)
co = p1["tasks"]["common_object"]
rg = p1["tasks"]["refer_grounding"]
mv = p1["tasks"]["multi_view"]
tasks_r = ["common_object\n(n=20)", "refer_grounding\n(n=24)", "multi_view\n(n=19 去重)"]
orig_r = [co["CO_orig_slot4"]["acc_at_0.5"] * 100, rg["RG_orig_slot2"]["acc_at_0.5"] * 100, mv["MV_orig_slot2"]["acc_at_0.5"] * 100]
slot1_r = [co["CO_target_first_slot1"]["acc_at_0.5"] * 100, rg["RG_target_first_slot1"]["acc_at_0.5"] * 100, mv["MV_target_first_slot1"]["acc_at_0.5"] * 100]
tl_r = [co["CO_tl_vam_decode"]["acc_at_0.5"] * 100, rg["RG_tl_vam_decode"]["acc_at_0.5"] * 100, mv["MV_tl_vam_decode"]["acc_at_0.5"] * 100]
sb_r = [co["CO_semantic_bridge_48tok"]["acc_at_0.5"] * 100, rg["RG_semantic_bridge"]["acc_at_0.5"] * 100, mv["MV_semantic_bridge"]["acc_at_0.5"] * 100]

xr = np.arange(len(tasks_r))
wr = 0.19
br1 = axes[1].bar(xr - 1.5 * wr, orig_r, wr, label="原始 Joint (目标在后)", color=C_RED)
br2 = axes[1].bar(xr - 0.5 * wr, slot1_r, wr, label="Target-First (目标在图1)", color=C_AMBER)
br3 = axes[1].bar(xr + 0.5 * wr, tl_r, wr, label="TL-VAM (仅解码期掩码)", color=C_SLATE)
br4 = axes[1].bar(xr + 1.5 * wr, sb_r, wr, label="Text-Bridge (单图隔离出框)", color=C_TEAL)
for bars in (br1, br2, br4):
    add_bar_labels(axes[1], bars, "{:.1f}", dy=1.2, fontsize=8.0)
axes[1].set_xticks(xr)
axes[1].set_xticklabels(tasks_r, fontsize=9)
axes[1].set_ylim(0, 96)
axes[1].set_ylabel("Acc@0.5 (%)")
axes[1].set_title("(b) 跨图依赖任务：顺序效应、解码掩码失效与文本桥接瓶颈", fontsize=11, fontweight="bold", pad=10)
axes[1].legend(frameon=False, loc="upper right", fontsize=8.2)

fig.suptitle("图 1：第一阶段先导实验（Qwen2.5-VL-7B，真实 MIG-Bench 四子任务）", fontsize=12.5, fontweight="bold", y=1.01)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig1_pilot1_migbench.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ============================================================
# FIGURE 2: 4-Model / 3-Architecture Double Dissociation + Vertical Drift
# ============================================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.2, 7.6), dpi=220, gridspec_kw={"height_ratios": [1.15, 1.0]})

models_info = [
    ("Qwen2.5-VL-7B\n(Qwen ViT · 像素坐标)", qwen_d["free_box"], qwen_d["som_selection"]),
    ("GLM-4.1V-9B\n(AimV2+GLM4 · 1000归一化)", glm_d["free_box"], glm_d["som_selection_v2"]),
    ("InternVL3-8B\n(InternViT分块 · 无3D MRoPE)", ivl_d["free_box"], ivl_d["som_selection"]),
    ("Migician-7B\n(630K 多图定位专项 SFT)", mig_d["free_box"], mig_d["som_selection"]),
]

xm = np.arange(len(models_info))
wm = 0.19
c0_acc = [m[1]["C0_target_only"]["acc_at_0.5"] * 100 for m in models_info]
c2_acc = [m[1]["C2_large_prefix"]["acc_at_0.5"] * 100 for m in models_info]
c3_acc = [m[1]["C3_large_suffix"]["acc_at_0.5"] * 100 for m in models_info]
c2_som = [m[2]["C2_large_prefix"]["sel_acc"] * 100 for m in models_info]

b_c0 = ax1.bar(xm - 1.5 * wm, c0_acc, wm, label="自由出框 C0 (仅目标图)", color=C_BLUE)
b_c2 = ax1.bar(xm - 0.5 * wm, c2_acc, wm, label="自由出框 C2 (大前置干扰图)", color=C_RED)
b_c3 = ax1.bar(xm + 0.5 * wm, c3_acc, wm, label="自由出框 C3 (干扰图移至目标后)", color=C_AMBER)
b_sm = ax1.bar(xm + 1.5 * wm, c2_som, wm, label="离散选号 SoM [1..4] (完全相同的 C2 前置输入)", color=C_TEAL)
for bars in (b_c0, b_c2, b_c3, b_sm):
    add_bar_labels(ax1, bars, "{:.1f}", dy=1.2, fontsize=8.3)
ax1.set_xticks(xm)
ax1.set_xticklabels([m[0] for m in models_info], fontsize=9.2)
ax1.set_ylim(0, 114)
ax1.set_ylabel("准确率 Acc@0.5 / SelAcc (%)")
ax1.set_title("(a) 识别完好 vs 坐标坍塌：三大独立通用架构均在 C2 前置干扰下自由出框骤降，但离散选号保持完好", fontsize=11, fontweight="bold", pad=8)
ax1.legend(frameon=False, ncol=2, loc="upper center", fontsize=8.8)

# Bottom panel: Unclipped vertical drift dy across C1, C2, C3
dy_c1 = [m[1]["C1_small_prefix"]["unclipped_mean_dy_vs_C0"] for m in models_info]
dy_c2 = [m[1]["C2_large_prefix"]["unclipped_mean_dy_vs_C0"] for m in models_info]
dy_c3 = [m[1]["C3_large_suffix"]["unclipped_mean_dy_vs_C0"] for m in models_info]

wd = 0.24
bd1 = ax2.bar(xm - wd, dy_c1, wd, label="C1: 小前置图 (112px)", color="#fbbf24")
bd2 = ax2.bar(xm, dy_c2, wd, label="C2: 大前置图 (448px / 多块)", color=C_RED)
bd3 = ax2.bar(xm + wd, dy_c3, wd, label="C3: 同干扰图移至后置 (Suffix)", color=C_TEAL)
ax2.axhline(0, color="#334155", linewidth=1.0)
for bars in (bd1, bd2, bd3):
    for b in bars:
        h = b.get_height()
        offset = 0.005 if h >= 0 else -0.005
        ax2.text(
            b.get_x() + b.get_width() / 2,
            h + offset,
            f"{h:+.3f}",
            ha="center",
            va="bottom" if h >= 0 else "top",
            fontsize=8.2,
            fontweight="bold",
            color="#1e293b",
        )
# Annotate C2 vs C3 Wilcoxon p-values
p_annots = [
    f"C2 vs C3:\np={cf_stats['Qwen2.5-VL-7B']['dy_C2_minus_C3_wilcoxon_p']:.1e}",
    f"C2 vs C3:\np={cf_stats['GLM-4.1V-9B']['dy_C2_minus_C3_wilcoxon_p']:.1e}",
    f"C2 vs C3:\np={ivl_d['stats']['dy_C2_minus_C3_p']:.1e}",
    f"C2 vs C0:\np={mig_d['stats']['dy_C2_minus_C0_p']:.3f}",
]
for idx, txt in enumerate(p_annots):
    ax2.text(idx, 0.205, txt, ha="center", va="top", fontsize=8.2, color="#475569", bbox=dict(boxstyle="round,pad=0.25", fc="#f1f5f9", ec="#cbd5e1"))

ax2.set_xticks(xm)
ax2.set_xticklabels([m[0].split("\n")[0] for m in models_info], fontsize=9.5, fontweight="bold")
ax2.set_ylim(-0.088, 0.218)
ax2.set_ylabel("未裁剪纵向偏移 Δy (相对 C0)")
ax2.set_title("(b) 跨家族单调向下坐标漂移（+Δy = 框向下偏移；后置 C3 立即消除向下漂移）", fontsize=11, fontweight="bold", pad=8)
ax2.legend(frameon=False, ncol=3, loc="lower right", fontsize=8.6)

fig.suptitle("图 2：四模型 / 三独立架构判别实验（32 个全新去重目标，统一 64-token 预算）", fontsize=12.5, fontweight="bold", y=1.01)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig2_cross_family_dissociation.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ============================================================
# FIGURE 3: Equal-Token Wide vs Tall Axis-Specific Bleed Proof
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3), dpi=220)
ws = wt_d["summary"]["C4_wide_448x112"]
ts = wt_d["summary"]["C5_tall_112x448"]
st = wt_d["tall_vs_wide_stats"]

# Left: Unclipped dx and dy
cats = ["宽前置图\n448×112\n(316.5 tokens)", "高前置图\n112×448\n(316.5 tokens)"]
dxs = [ws["unclipped_mean_dx_vs_C0"], ts["unclipped_mean_dx_vs_C0"]]
dys = [ws["unclipped_mean_dy_vs_C0"], ts["unclipped_mean_dy_vs_C0"]]
xw = np.arange(2)
bw = 0.30
b_dx = ax1.bar(xw - bw / 2, dxs, bw, label="横向偏移 +Δx (向右)", color=C_AMBER)
b_dy = ax1.bar(xw + bw / 2, dys, bw, label="纵向偏移 +Δy (向下)", color=C_PURPLE)
for bars in (b_dx, b_dy):
    for b in bars:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.004, f"+{h:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax1.set_xticks(xw)
ax1.set_xticklabels(cats, fontsize=9.5)
ax1.set_ylim(0, 0.195)
ax1.set_ylabel("未裁剪中心坐标偏移 (相对 C0)")
ax1.set_title("(a) 轴向定向坐标偏移（配对 Wilcoxon 检验）", fontsize=11, fontweight="bold")
ax1.legend(frameon=False, loc="upper left", fontsize=8.8)

# Right: Raw Out-of-Bounds Overflow Rate
ovx = [ws["overflow_x_rate"] * 100, ts["overflow_x_rate"] * 100]
ovy = [ws["overflow_y_rate"] * 100, ts["overflow_y_rate"] * 100]
b_ox = ax2.bar(xw - bw / 2, ovx, bw, label="横向越界率 (x2 > W)", color=C_AMBER)
b_oy = ax2.bar(xw + bw / 2, ovy, bw, label="纵向越界率 (y2 > H)", color=C_PURPLE)
add_bar_labels(ax2, b_ox, "{:.1f}%", dy=1.0, fontsize=9)
add_bar_labels(ax2, b_oy, "{:.1f}%", dy=1.0, fontsize=9)
ax2.set_xticks(xw)
ax2.set_xticklabels(cats, fontsize=9.5)
ax2.set_ylim(0, 44)
ax2.set_ylabel("原始坐标越界比例 (%)")
ax2.set_title("(b) 轴向越界率反转（宽图推高 x 越界，高图推高 y 越界）", fontsize=11, fontweight="bold")
ax2.legend(frameon=False, loc="upper left", fontsize=8.8)

fig.suptitle("图 3：等 Token 因果机制实验（Qwen2.5-VL-7B，n=32）：证明 2D 空间外延轴向渗透，而非一维长度干扰", fontsize=12, fontweight="bold", y=1.02)
fig.text(
    0.5, -0.04,
    f"配对 Wilcoxon 检验 (Tall − Wide, n=31):  Δx = {st['dx_tall_minus_wide_mean']:+.3f} (p = {st['dx_tall_minus_wide_p']:.4f})   |   Δy = {st['dy_tall_minus_wide_mean']:+.3f} (p = {st['dy_tall_minus_wide_p']:.4f})",
    ha="center", va="top", fontsize=9.2, fontweight="bold", color="#1e293b",
    bbox=dict(boxstyle="round,pad=0.4", fc="#fef3c7", ec="#f59e0b"),
)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig3_axis_specific_bleed.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ============================================================
# FIGURE 4: Route A (IPS) Head-to-Head Evaluation & Stability
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6), dpi=220)

# Left: multi_view (n=32 unique) + refer_grounding (n=24 unique)
methods = ["Joint\n[Ref,Tgt]", "Target-First\n[Tgt,Ref]", "Text-Bridge\n(纯文本中介)", "IPS (Ours)\n孤立提议+选号"]
mv_s = mv_ips["summary"]
rg_s = rg_ips["summary"]
mv_acc = [mv_s["Joint"]["acc_at_0.5"]*100, mv_s["Target_First"]["acc_at_0.5"]*100, mv_s["Text_Bridge"]["acc_at_0.5"]*100, mv_s["IPS_Ours"]["acc_at_0.5"]*100]
rg_acc = [rg_s["Joint"]["acc_at_0.5"]*100, rg_s["Target_First"]["acc_at_0.5"]*100, rg_s["Text_Bridge"]["acc_at_0.5"]*100, rg_s["IPS_Ours"]["acc_at_0.5"]*100]

xm4 = np.arange(len(methods))
w4 = 0.34
bm = ax1.bar(xm4 - w4 / 2, mv_acc, w4, label="multi_view (n=32 多实例跨视角)", color=C_BLUE)
br = ax1.bar(xm4 + w4 / 2, rg_acc, w4, label="refer_grounding (n=24 单实例参考)", color=C_TEAL)
add_bar_labels(ax1, bm, "{:.1f}", dy=1.2, fontsize=8.6)
add_bar_labels(ax1, br, "{:.1f}", dy=1.2, fontsize=8.6)
ax1.set_xticks(xm4)
ax1.set_xticklabels(methods, fontsize=8.8)
ax1.set_ylim(0, 88)
ax1.set_ylabel("Acc@0.5 (%)")
ax1.set_title("(a) 零训练 Route A (IPS) 与基线对比（统一 64-token 预算）", fontsize=10.8, fontweight="bold")
ax1.legend(frameon=False, loc="upper left", fontsize=8.6)

# Right: IPS Error Decomposition + Mirror Stability vs Joint
decomp = mv_s["IPS_decomposition"]
cats_r = [
    "multi_view\n候选召回\nRec@0.5",
    "multi_view\n召回后选对\nSelAcc|Rec",
    "multi_view\n镜像下选同号\nSame ID",
    "multi_view\nIPS 镜像\nSelf-IoU",
    "multi_view\nJoint 镜像\nSelf-IoU",
]
vals_r = [
    decomp["proposal_recall_at_0.5"] * 100,
    decomp["sel_acc_given_recalled"] * 100,
    decomp["mirror_same_candidate_rate"] * 100,
    decomp["mirror_mean_self_iou"] * 100,
    p1["tasks"]["multi_view"]["mirror_geometry_stats"]["mean_self_iou"] * 100,
]
cols_r = [C_AMBER, C_BLUE, C_TEAL, C_TEAL, C_RED]
xr5 = np.arange(len(cats_r))
b_dec = ax2.bar(xr5, vals_r, 0.56, color=cols_r)
add_bar_labels(ax2, b_dec, "{:.1f}%", dy=1.5, fontsize=8.8)
ax2.set_xticks(xr5)
ax2.set_xticklabels(cats_r, fontsize=8.4)
ax2.set_ylim(0, 102)
ax2.set_ylabel("比例 / Self-IoU (×100)")
ax2.set_title("(b) IPS 误差拆解与视角镜像鲁棒性（Joint 0.139 → IPS 0.861）", fontsize=10.8, fontweight="bold")

fig.suptitle("图 4：零训练 Route A（Isolated-Proposal Selection）在真实跨视角与参考定位上的验证", fontsize=12, fontweight="bold", y=1.01)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig4_routeA_ips_eval.png", dpi=220, bbox_inches="tight")
plt.close(fig)

print("Generated 4 PNG figures in:", FIG_DIR)
for p in sorted(FIG_DIR.glob("*.png")):
    print(" ", p.name, p.stat().st_size, "bytes")
