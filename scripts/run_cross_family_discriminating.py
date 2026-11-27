"""Stage 2 (Run 1): Cross-Family Double-Dissociation Benchmark.

Evaluates 4 models spanning 3 independent VLM architectures + 1 multi-image SFT specialist
on 32 fresh, strictly path-disjoint MIG-Bench targets under an equal 64-token budget:
  - qwen25vl  : Qwen/Qwen2.5-VL-7B-Instruct   (Qwen-ViT + Qwen2.5, pixel coords)
  - glm41v    : zai-org/GLM-4.1V-9B-Thinking  (AimV2 + GLM-4, [0, 1000] coords)
  - internvl3 : OpenGVLab/InternVL3-8B-hf     (InternViT tiled, no 3D MRoPE, [0, 1000])
  - migician  : Michael4933/Migician          (Qwen2-VL + MGrounding-630k SFT, [0, 1000])

For each model, runs BOTH:
  1) Free-form bounding-box regression across C0 (Target Only), C1 (Small Prefix 112px),
     C2 (Large Prefix 448px), and C3 (Large Suffix 448px), logging unclipped (dx, dy) and
     raw x/y out-of-bounds overflow alongside clipped Acc@0.5 and mIoU.
  2) Paired Fixed-Candidate Set-of-Mark (SoM [1..4]) discrete ID selection on the exact
     same 32 targets and 4 context conditions.

Usage:
  python scripts/run_cross_family_discriminating.py --model qwen25vl --data-dir /content/mig_bench
"""

import argparse
import json
import pathlib
import random
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import wilcoxon
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
)

MAX_SIDE = 448
MAX_NEW_TOKENS = 64

MODEL_REGISTRY = {
    "qwen25vl": {
        "model_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "coord_mode": "pixel",
    },
    "glm41v": {
        "model_id": "zai-org/GLM-4.1V-9B-Thinking",
        "coord_mode": "norm1000",
    },
    "internvl3": {
        "model_id": "OpenGVLab/InternVL3-8B-hf",
        "coord_mode": "norm1000",
    },
    "migician": {
        "model_id": "Michael4933/Migician",
        "coord_mode": "norm1000",
    },
}


def resolve_image_path(data_dir: pathlib.Path, rel_path: str) -> pathlib.Path:
    clean = rel_path.lstrip("./")
    for cand in (
        data_dir / "home" / "liyou" / "open_source" / clean,
        data_dir / clean,
        data_dir / clean.replace("MIG-Bench/", "", 1),
        data_dir / "images" / clean.split("images/", 1)[-1],
    ):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Could not resolve {rel_path} under {data_dir}")


def load_resized(path: pathlib.Path, max_side: int = MAX_SIDE) -> Image.Image:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    scale = min(max_side / max(w, h), 1.0)
    nw = max(28, int(round((w * scale) / 28.0)) * 28)
    nh = max(28, int(round((h * scale) / 28.0)) * 28)
    if (nw, nh) != (w, h):
        img = img.resize((nw, nh), Image.BICUBIC)
    return img


def compute_iou(a: Optional[List[float]], b: List[float]) -> float:
    if a is None or len(a) != 4:
        return 0.0
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    u = aa + ab - inter
    return float(inter / u) if u > 1e-8 else 0.0


def parse_box_unclipped(text: str, w: int, h: int, coord_mode: str) -> dict:
    """Parse native bounding box without prematurely discarding raw out-of-bounds values."""
    patterns = [
        r'"bbox_2d"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]',
        r'\[\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]\]',
        r'\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)\s*,\s*\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)',
        r'\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]',
    ]
    nums = None
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            nums = [float(m.group(i)) for i in range(1, 5)]
            break
    if nums is None:
        return {
            "parsed": False,
            "raw_nums": None,
            "norm_unclipped": None,
            "norm_clipped": None,
            "overflow_x": False,
            "overflow_y": False,
            "zero_area": False,
        }
    if coord_mode == "pixel":
        x1, y1, x2, y2 = nums[0] / w, nums[1] / h, nums[2] / w, nums[3] / h
    else:
        x1, y1, x2, y2 = nums[0] / 1000.0, nums[1] / 1000.0, nums[2] / 1000.0, nums[3] / 1000.0
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    ov_x = (x1 < -0.01) or (x2 > 1.01)
    ov_y = (y1 < -0.01) or (y2 > 1.01)
    clipped = [
        max(0.0, min(1.0, x1)),
        max(0.0, min(1.0, y1)),
        max(0.0, min(1.0, x2)),
        max(0.0, min(1.0, y2)),
    ]
    zero_area = (clipped[2] - clipped[0]) * (clipped[3] - clipped[1]) < 1e-6
    return {
        "parsed": True,
        "raw_nums": nums,
        "norm_unclipped": [x1, y1, x2, y2],
        "norm_clipped": clipped,
        "overflow_x": ov_x,
        "overflow_y": ov_y,
        "zero_area": zero_area,
    }


def make_som_probe_image(img: Image.Image, gt_box: List[float], sample_id: int) -> Tuple[Image.Image, int]:
    """Build deterministic 4-candidate SoM probe (1 GT + 3 non-overlapping distractors)."""
    rng = random.Random(2026 + sample_id)
    gw = max(0.08, gt_box[2] - gt_box[0])
    gh = max(0.08, gt_box[3] - gt_box[1])
    cands = [gt_box]
    tries = 0
    while len(cands) < 4 and tries < 300:
        tries += 1
        bw = min(0.65, max(0.08, gw * rng.uniform(0.75, 1.25)))
        bh = min(0.65, max(0.08, gh * rng.uniform(0.75, 1.25)))
        x1 = rng.uniform(0.02, max(0.03, 0.98 - bw))
        y1 = rng.uniform(0.02, max(0.03, 0.98 - bh))
        box = [x1, y1, min(0.99, x1 + bw), min(0.99, y1 + bh)]
        if all(compute_iou(box, prev) < 0.15 for prev in cands):
            cands.append(box)
    order = list(range(len(cands)))
    rng.shuffle(order)
    gt_cid = order.index(0) + 1
    shuffled = [cands[i] for i in order]

    out = img.copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    colors = ["#ef4444", "#2563eb", "#16a34a", "#d97706"]
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except Exception:
        font = ImageFont.load_default()
    for idx, b in enumerate(shuffled):
        cid = idx + 1
        col = colors[idx % len(colors)]
        x1, y1, x2, y2 = int(b[0] * w), int(b[1] * h), int(b[2] * w), int(b[3] * h)
        draw.rectangle([x1, y1, x2, y2], outline=col, width=2)
        ty = max(0, y1 - 16) if y1 >= 16 else y1
        draw.rectangle([x1, ty, x1 + 16, ty + 16], fill=col)
        draw.text((x1 + 4, ty + 1), str(cid), fill="white", font=font)
    return out, gt_cid


def parse_som_choice(text: str) -> Optional[int]:
    m = re.search(r'(?:box|choice|id|number)\s*[:#]?\s*([1-4])', text, re.I)
    if m:
        return int(m.group(1))
    nums = [int(x) for x in re.findall(r'\b([1-4])\b', text)]
    return nums[0] if nums else None


class MultiFamilyRunner:
    def __init__(self, family: str):
        cfg = MODEL_REGISTRY[family]
        self.family = family
        self.model_id = cfg["model_id"]
        self.coord_mode = cfg["coord_mode"]
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if family == "qwen25vl":
            self.processor = AutoProcessor.from_pretrained(
                self.model_id, min_pixels=28 * 28, max_pixels=MAX_SIDE * MAX_SIDE
            )
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_id, torch_dtype=dtype, device_map="auto"
            ).eval()
        else:
            self.processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True)
            self.model = AutoModelForImageTextToText.from_pretrained(
                self.model_id, torch_dtype=dtype, device_map="auto", trust_remote_code=True
            ).eval()

    def build_freebox_prompt(self, expr: str, n_images: int, target_slot: int) -> str:
        loc = "this image" if n_images == 1 else f"Image {target_slot}"
        if self.family == "qwen25vl":
            return f'Locate "{expr}" in {loc}. Output ONLY JSON: {{"bbox_2d": [x1, y1, x2, y2]}}.'
        if self.family == "glm41v":
            return f'Please find the bounding box of "{expr}" in {loc} using [0, 1000] normalized coordinates.'
        if self.family == "internvl3":
            return f'Please provide the bounding box coordinate of the region described by "{expr}" in {loc}.'
        # Migician native Qwen2-VL grounding prompt
        return f'Locate <|object_ref_start|>{expr}<|object_ref_end|> in {loc}.'

    def build_som_prompt(self, expr: str, n_images: int, target_slot: int) -> str:
        loc = "this image" if n_images == 1 else f"Image {target_slot}"
        return (
            f'{loc} contains four numbered bounding boxes (1, 2, 3, 4). '
            f'Which single box number (1, 2, 3, or 4) best matches "{expr}"? '
            'Answer with the box number only.'
        )

    @torch.inference_mode()
    def generate(self, images: List[Image.Image], prompt: str) -> Tuple[str, int, int]:
        content = []
        for idx, img in enumerate(images):
            if len(images) > 1:
                content.append({"type": "text", "text": f"Image {idx + 1}:"})
            content.append({"type": "image", "image": img})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=images, padding=True, return_tensors="pt").to(self.model.device)
        in_toks = int(inputs["input_ids"].shape[1])
        out_ids = self.model.generate(**inputs, do_sample=False, max_new_tokens=MAX_NEW_TOKENS)
        gen = out_ids[0, in_toks:]
        raw = self.processor.tokenizer.decode(gen, skip_special_tokens=False).strip()
        return raw, in_toks, int(gen.shape[0])


def summarize_and_test(free_recs: List[dict], som_recs: List[dict]) -> dict:
    by_cond: Dict[str, List[dict]] = {}
    for r in free_recs:
        by_cond.setdefault(r["condition"], []).append(r)
    c0_map = {r["sample_id"]: r for r in by_cond["C0_target_only"]}

    free_summary = {}
    for cond, recs in by_cond.items():
        parsed = [r for r in recs if r["parsed"]]
        dxs, dys = [], []
        for r in parsed:
            c0 = c0_map.get(r["sample_id"])
            if c0 and c0["parsed"]:
                b, b0 = r["norm_unclipped"], c0["norm_unclipped"]
                dxs.append(0.5 * (b[0] + b[2]) - 0.5 * (b0[0] + b0[2]))
                dys.append(0.5 * (b[1] + b[3]) - 0.5 * (b0[1] + b0[3]))
        free_summary[cond] = {
            "n": len(recs),
            "parse_rate": float(np.mean([r["parsed"] for r in recs])),
            "zero_area_rate": float(np.mean([r["zero_area"] for r in parsed])) if parsed else 0.0,
            "overflow_x_rate": float(np.mean([r["overflow_x"] for r in parsed])) if parsed else 0.0,
            "overflow_y_rate": float(np.mean([r["overflow_y"] for r in parsed])) if parsed else 0.0,
            "acc_at_0.5": float(np.mean([r["iou"] >= 0.5 for r in recs])),
            "mean_iou": float(np.mean([r["iou"] for r in recs])),
            "unclipped_mean_dx_vs_C0": float(np.mean(dxs)) if dxs else 0.0,
            "unclipped_mean_dy_vs_C0": float(np.mean(dys)) if dys else 0.0,
            "mean_in_tokens": float(np.mean([r["in_tokens"] for r in recs])),
        }

    som_by_cond: Dict[str, List[dict]] = {}
    for r in som_recs:
        som_by_cond.setdefault(r["condition"], []).append(r)
    som_summary = {
        cond: {"n": len(recs), "sel_acc": float(np.mean([r["correct"] for r in recs]))}
        for cond, recs in som_by_cond.items()
    }

    # Paired Wilcoxon tests: C2 vs C0 and C2 vs C3
    c2_map = {r["sample_id"]: r for r in by_cond["C2_large_prefix"]}
    c3_map = {r["sample_id"]: r for r in by_cond["C3_large_suffix"]}
    ids = sorted(c0_map)
    iou_c2_c0 = [c2_map[i]["iou"] - c0_map[i]["iou"] for i in ids]
    iou_c2_c3 = [c2_map[i]["iou"] - c3_map[i]["iou"] for i in ids]
    dy_c2_c0, dy_c2_c3 = [], []
    for i in ids:
        if c2_map[i]["parsed"] and c0_map[i]["parsed"]:
            b2, b0 = c2_map[i]["norm_unclipped"], c0_map[i]["norm_unclipped"]
            dy_c2_c0.append(0.5 * (b2[1] + b2[3]) - 0.5 * (b0[1] + b0[3]))
        if c2_map[i]["parsed"] and c3_map[i]["parsed"]:
            b2, b3 = c2_map[i]["norm_unclipped"], c3_map[i]["norm_unclipped"]
            dy_c2_c3.append(0.5 * (b2[1] + b2[3]) - 0.5 * (b3[1] + b3[3]))

    stats = {
        "miou_C2_vs_C0_diff": float(np.mean(iou_c2_c0)),
        "miou_C2_vs_C0_p": float(wilcoxon(iou_c2_c0).pvalue),
        "miou_C2_vs_C3_diff": float(np.mean(iou_c2_c3)),
        "miou_C2_vs_C3_p": float(wilcoxon(iou_c2_c3).pvalue),
        "dy_C2_minus_C0_mean": float(np.mean(dy_c2_c0)),
        "dy_C2_minus_C0_p": float(wilcoxon(dy_c2_c0).pvalue),
        "dy_C2_minus_C3_mean": float(np.mean(dy_c2_c3)),
        "dy_C2_minus_C3_p": float(wilcoxon(dy_c2_c3).pvalue),
    }
    return {"free_box": free_summary, "som_selection": som_summary, "stats": stats}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODEL_REGISTRY.keys()), required=True)
    parser.add_argument("--targets", type=pathlib.Path, default=pathlib.Path("results/discriminating/fresh_targets_32.json"))
    parser.add_argument("--data-dir", type=pathlib.Path, default=pathlib.Path("/content/mig_bench"))
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("outputs/discriminating"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    targets = json.loads(args.targets.read_text(encoding="utf-8"))
    runner = MultiFamilyRunner(args.model)

    free_recs, som_recs = [], []
    for item in targets:
        sid = item["id"]
        gt = item["gt_box"]
        expr = item["expr"]
        t_img = load_resized(resolve_image_path(args.data_dir, item["target_path"]), MAX_SIDE)
        d_raw = load_resized(resolve_image_path(args.data_dir, item["distractor_path"]), MAX_SIDE)
        d_small = d_raw.resize((112, 112), Image.BICUBIC)
        d_large = d_raw.resize((448, 448), Image.BICUBIC)
        som_img, gt_cid = make_som_probe_image(t_img, gt, sid)

        cond_specs = [
            ("C0_target_only", [t_img], [som_img], 1),
            ("C1_small_prefix", [d_small, t_img], [d_small, som_img], 2),
            ("C2_large_prefix", [d_large, t_img], [d_large, som_img], 2),
            ("C3_large_suffix", [t_img, d_large], [som_img, d_large], 1),
        ]
        for cname, f_imgs, s_imgs, tgt_slot in cond_specs:
            raw_f, in_t, out_t = runner.generate(f_imgs, runner.build_freebox_prompt(expr, len(f_imgs), tgt_slot))
            pd = parse_box_unclipped(raw_f, t_img.width, t_img.height, runner.coord_mode)
            iou = compute_iou(pd["norm_clipped"], gt)
            free_recs.append({
                "model": runner.model_id,
                "sample_id": sid,
                "condition": cname,
                "tgt_size": [t_img.width, t_img.height],
                "in_tokens": in_t,
                "out_tokens": out_t,
                "raw": raw_f,
                "gt_box": gt,
                "iou": iou,
                **pd,
            })

            raw_s, _, _ = runner.generate(s_imgs, runner.build_som_prompt(expr, len(s_imgs), tgt_slot))
            pred_cid = parse_som_choice(raw_s)
            som_recs.append({
                "model": runner.model_id,
                "sample_id": sid,
                "condition": cname,
                "gt_cid": gt_cid,
                "pred_cid": pred_cid,
                "correct": pred_cid == gt_cid,
                "raw": raw_s,
            })

    summary = summarize_and_test(free_recs, som_recs)
    (args.out_dir / f"{args.model}_recs.jsonl").write_text(
        "\n".join(json.dumps(r) for r in free_recs) + "\n", encoding="utf-8"
    )
    (args.out_dir / f"{args.model}_som_recs.jsonl").write_text(
        "\n".join(json.dumps(r) for r in som_recs) + "\n", encoding="utf-8"
    )
    (args.out_dir / f"{args.model}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
