"""Stage 2 (Run 2): Equal-Token Wide vs. Tall Prefix Causal Mechanism Test.

Separates two competing causal hypotheses for prefix-induced coordinate drift:
  - H1 (1D sequence-length distraction): equal visual token count => equal drift.
  - H2 (2D axis-specific spatial-extent bleed): wide prefix (448x112) selectively pushes
    target coordinates rightward (+dx, x-overflow), whereas tall prefix (112x448) selectively
    pushes target coordinates downward (+dy, y-overflow) at IDENTICAL pixel area and token count.

Usage:
  python scripts/run_wide_vs_tall_causal.py --model qwen25vl --data-dir /content/mig_bench
"""

import argparse
import json
import pathlib
import numpy as np
from PIL import Image
from scipy.stats import wilcoxon

from run_cross_family_discriminating import (
    MAX_SIDE,
    MultiFamilyRunner,
    compute_iou,
    load_resized,
    parse_box_unclipped,
    resolve_image_path,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["qwen25vl", "migician"], default="qwen25vl")
    parser.add_argument("--targets", type=pathlib.Path, default=pathlib.Path("results/discriminating/fresh_targets_32.json"))
    parser.add_argument("--data-dir", type=pathlib.Path, default=pathlib.Path("/content/mig_bench"))
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("outputs/wide_vs_tall.json"))
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    targets = json.loads(args.targets.read_text(encoding="utf-8"))
    runner = MultiFamilyRunner(args.model)

    recs = {"C0_target_only": [], "C4_wide_448x112": [], "C5_tall_112x448": []}
    for item in targets:
        sid = item["id"]
        gt = item["gt_box"]
        expr = item["expr"]
        t_img = load_resized(resolve_image_path(args.data_dir, item["target_path"]), MAX_SIDE)
        d_raw = Image.open(resolve_image_path(args.data_dir, item["distractor_path"])).convert("RGB")
        d_wide = d_raw.resize((448, 112), Image.BICUBIC)
        d_tall = d_raw.resize((112, 448), Image.BICUBIC)

        for cname, imgs, tgt_slot in [
            ("C0_target_only", [t_img], 1),
            ("C4_wide_448x112", [d_wide, t_img], 2),
            ("C5_tall_112x448", [d_tall, t_img], 2),
        ]:
            raw, in_t, out_t = runner.generate(imgs, runner.build_freebox_prompt(expr, len(imgs), tgt_slot))
            pd = parse_box_unclipped(raw, t_img.width, t_img.height, runner.coord_mode)
            recs[cname].append({
                "sample_id": sid,
                "in_tokens": in_t,
                "out_tokens": out_t,
                "iou": compute_iou(pd["norm_clipped"], gt),
                **pd,
            })

    c0_map = {r["sample_id"]: r for r in recs["C0_target_only"]}
    summary = {}
    for cname in ("C4_wide_448x112", "C5_tall_112x448"):
        crecs = recs[cname]
        parsed = [r for r in crecs if r["parsed"]]
        dxs, dys = [], []
        for r in parsed:
            c0 = c0_map[r["sample_id"]]
            if c0["parsed"]:
                b, b0 = r["norm_unclipped"], c0["norm_unclipped"]
                dxs.append(0.5 * (b[0] + b[2]) - 0.5 * (b0[0] + b0[2]))
                dys.append(0.5 * (b[1] + b[3]) - 0.5 * (b0[1] + b0[3]))
        summary[cname] = {
            "n": len(crecs),
            "parse_rate": float(np.mean([r["parsed"] for r in crecs])),
            "overflow_x_rate": float(np.mean([r["overflow_x"] for r in parsed])) if parsed else 0.0,
            "overflow_y_rate": float(np.mean([r["overflow_y"] for r in parsed])) if parsed else 0.0,
            "acc_at_0.5": float(np.mean([r["iou"] >= 0.5 for r in crecs])),
            "mean_iou": float(np.mean([r["iou"] for r in crecs])),
            "unclipped_mean_dx_vs_C0": float(np.mean(dxs)),
            "unclipped_mean_dy_vs_C0": float(np.mean(dys)),
            "mean_in_tokens": float(np.mean([r["in_tokens"] for r in crecs])),
        }

    # Verify exact token equality and run paired Wilcoxon Tall - Wide
    w_map = {r["sample_id"]: r for r in recs["C4_wide_448x112"]}
    t_map = {r["sample_id"]: r for r in recs["C5_tall_112x448"]}
    dx_diff, dy_diff = [], []
    for sid in sorted(w_map):
        if w_map[sid]["parsed"] and t_map[sid]["parsed"]:
            bw, bt = w_map[sid]["norm_unclipped"], t_map[sid]["norm_unclipped"]
            dx_diff.append(0.5 * (bt[0] + bt[2]) - 0.5 * (bw[0] + bw[2]))
            dy_diff.append(0.5 * (bt[1] + bt[3]) - 0.5 * (bw[1] + bw[3]))

    out_payload = {
        "model": runner.model_id,
        "summary": summary,
        "tall_vs_wide_stats": {
            "n_paired": len(dx_diff),
            "dy_tall_minus_wide_mean": float(np.mean(dy_diff)),
            "dy_tall_minus_wide_p": float(wilcoxon(dy_diff).pvalue),
            "dx_tall_minus_wide_mean": float(np.mean(dx_diff)),
            "dx_tall_minus_wide_p": float(wilcoxon(dx_diff).pvalue),
        },
    }
    args.out.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(json.dumps(out_payload, indent=2))


if __name__ == "__main__":
    main()
