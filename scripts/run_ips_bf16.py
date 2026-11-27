"""Stage 2 (Run 3): Training-Free Isolated-Proposal Selection (IPS, Detector-Only SoM) in BF16.

Compares 4 training-free methods under a uniform 64-token budget on strictly deduplicated
MIG-Bench multi_view (n=32 unique pairs, plus Mirror(View1) stability) and refer_grounding (n=24):
  1. Joint [Ref, Tgt]
  2. Target-First [Tgt, Ref]
  3. Text-Bridge (isolated VLM box from reference description)
  4. IPS (Ours): Isolated GroundingDINO-Base top-K proposals on Target ONLY + SoM ID selection

Reports Acc@0.5, mIoU, Proposal Recall (Rec@0.5), Conditional Selection Accuracy (SelAcc | Rec),
and View-1 Mirror Same-ID Rate & Self-IoU.

Usage:
  python scripts/run_ips_bf16.py --task multi_view --out outputs/run3a_multiview_ips.json
"""

import argparse
import json
import pathlib
import random
import numpy as np

from run_stage3_hybrid_ips import (
    GDINOProposer,
    MAX_SIDE,
    QwenRunner,
    build_stage3_pairs,
    compute_iou,
    download_mig_bench,
    draw_som_boxes,
    load_resized,
    parse_bbox_detailed,
    parse_choice_id,
    resolve_image_path,
)


def run_ips_eval(task_name: str, pairs: list, qwen: QwenRunner, gdino: GDINOProposer) -> dict:
    is_mv = task_name == "multi_view"
    details = {"Joint": [], "Target_First": [], "Text_Bridge": [], "IPS_Ours": []}

    for idx, p in enumerate(pairs):
        ref_img = load_resized(resolve_image_path(p["ref_image"]), MAX_SIDE)
        tgt_img = load_resized(resolve_image_path(p["target_image"]), MAX_SIDE)
        gt = p["gt_box"]

        if is_mv:
            j_prompt = 'Image 1 has a red bounding box around the target object. Locate that exact same object in Image 2. Output ONLY JSON: {"bbox_2d": [x1, y1, x2, y2]}.'
            tf_prompt = 'Image 2 has a red bounding box around the target object. Locate that exact same object in Image 1. Output ONLY JSON: {"bbox_2d": [x1, y1, x2, y2]}.'
            desc_prompt = "Describe the object inside the red bounding box in this image in 6-12 words. Output ONLY the short description."
            cat_prompt = "What 1-2 word general object category is inside the red box? Output ONLY 1-2 lowercase words."
        else:
            j_prompt = 'Image 1 shows a reference object. Locate this same object in Image 2. Output ONLY JSON: {"bbox_2d": [x1, y1, x2, y2]}.'
            tf_prompt = 'Image 2 shows a reference object. Locate this same object in Image 1. Output ONLY JSON: {"bbox_2d": [x1, y1, x2, y2]}.'
            desc_prompt = "Describe the main object in this image in 6-12 words. Output ONLY the short description."
            cat_prompt = "What 1-2 word general object category is the main object in this image? Output ONLY 1-2 lowercase words."

        raw_j, _, _, _ = qwen.generate([ref_img, tgt_img], j_prompt)
        pd_j = parse_bbox_detailed(raw_j, tgt_img.width, tgt_img.height)
        details["Joint"].append({"id": idx, "iou": compute_iou(pd_j["clipped"], gt), "parsed": pd_j["parsed"], "raw": raw_j})

        raw_tf, _, _, _ = qwen.generate([tgt_img, ref_img], tf_prompt)
        pd_tf = parse_bbox_detailed(raw_tf, tgt_img.width, tgt_img.height)
        details["Target_First"].append({"id": idx, "iou": compute_iou(pd_tf["clipped"], gt), "parsed": pd_tf["parsed"]})

        desc, _, _, _ = qwen.generate([ref_img], desc_prompt, max_new_tokens=32)
        raw_tb, _, _, _ = qwen.generate([tgt_img], f'Locate "{desc}" in this image. Output ONLY JSON: {{"bbox_2d": [x1, y1, x2, y2]}}.')
        pd_tb = parse_bbox_detailed(raw_tb, tgt_img.width, tgt_img.height)
        details["Text_Bridge"].append({"id": idx, "iou": compute_iou(pd_tb["clipped"], gt), "parsed": pd_tb["parsed"], "desc": desc, "raw": raw_tb})

        # IPS (Detector-Only Isolated Proposal Pool, K=6)
        cat, _, _, _ = qwen.generate([ref_img], cat_prompt, max_new_tokens=8)
        cands, _ = gdino.propose(tgt_img, cat, max_k=6, threshold=0.18)
        if not cands:
            cands, _ = gdino.propose(tgt_img, "object", max_k=6, threshold=0.15)
        recalled = any(compute_iou(b, gt) >= 0.5 for b in cands)

        rng = random.Random(42 + idx)
        order = list(range(len(cands)))
        rng.shuffle(order)
        cands = [cands[i] for i in order]

        if not cands:
            pred_box, sel_id = pd_tb["clipped"], None
        elif len(cands) == 1:
            pred_box, sel_id = cands[0], 1
        else:
            marked = draw_som_boxes(tgt_img, cands)
            k = len(cands)
            sel_prompt = (
                f"Image 1 shows the target reference object. Image 2 has {k} numbered candidate boxes (1 to {k}). "
                f"Which numbered box (1 to {k}) in Image 2 matches the reference object in Image 1? Output ONLY the single digit."
            )
            raw_sel, _, _, _ = qwen.generate([ref_img, marked], sel_prompt, max_new_tokens=16)
            sel_id = parse_choice_id(raw_sel, k)
            pred_box = cands[sel_id - 1] if sel_id is not None else cands[0]

        rec = {
            "id": idx,
            "iou": compute_iou(pred_box, gt),
            "cat": cat,
            "n_cands": len(cands),
            "recalled": recalled,
        }

        if is_mv:
            ref_mir = load_resized(resolve_image_path(p["ref_image"]), MAX_SIDE, mirror=True)
            if len(cands) <= 1:
                sel_m, box_m = sel_id, pred_box
            else:
                marked = draw_som_boxes(tgt_img, cands)
                raw_m, _, _, _ = qwen.generate([ref_mir, marked], sel_prompt, max_new_tokens=16)
                sel_m = parse_choice_id(raw_m, len(cands))
                box_m = cands[sel_m - 1] if sel_m is not None else cands[0]
            rec["iou_mirror"] = compute_iou(box_m, gt)
            rec["same_id"] = (sel_m == sel_id) and (sel_id is not None)
            rec["self_iou"] = compute_iou(pred_box, box_m)

        details["IPS_Ours"].append(rec)

    def agg(key):
        ious = [r["iou"] for r in details[key]]
        return {"n": len(ious), "acc_at_0.5": float(np.mean([v >= 0.5 for v in ious])), "mean_iou": float(np.mean(ious))}

    ips_recs = details["IPS_Ours"]
    rec_ious = [r["iou"] for r in ips_recs if r["recalled"]]
    summary = {
        "Joint": agg("Joint"),
        "Target_First": agg("Target_First"),
        "Text_Bridge": agg("Text_Bridge"),
        "IPS_Ours": agg("IPS_Ours"),
        "IPS_decomposition": {
            "proposal_recall_at_0.5": float(np.mean([r["recalled"] for r in ips_recs])),
            "sel_acc_given_recalled": float(np.mean([v >= 0.5 for v in rec_ious])) if rec_ious else 0.0,
            "mean_num_proposals": float(np.mean([r["n_cands"] for r in ips_recs])),
        },
    }
    if is_mv:
        summary["IPS_Ours_MirrorView1"] = {
            "n": len(ips_recs),
            "acc_at_0.5": float(np.mean([r["iou_mirror"] >= 0.5 for r in ips_recs])),
            "mean_iou": float(np.mean([r["iou_mirror"] for r in ips_recs])),
        }
        summary["IPS_decomposition"]["mirror_same_candidate_rate"] = float(np.mean([r["same_id"] for r in ips_recs]))
        summary["IPS_decomposition"]["mirror_mean_self_iou"] = float(np.mean([r["self_iou"] for r in ips_recs]))

    return {"summary": summary, "details": details}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["multi_view", "refer_grounding"], required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()

    rows = download_mig_bench()
    mv_pairs, rg_pairs = build_stage3_pairs(rows)
    pairs = mv_pairs if args.task == "multi_view" else rg_pairs
    qwen = QwenRunner("Qwen/Qwen2.5-VL-7B-Instruct")
    gdino = GDINOProposer("IDEA-Research/grounding-dino-base")

    res = run_ips_eval(args.task, pairs, qwen, gdino)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res["summary"], indent=2))


if __name__ == "__main__":
    main()
