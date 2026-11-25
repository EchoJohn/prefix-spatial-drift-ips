"""Stage 3 Lightweight Verification:
1) Label-Counterbalancing Control (Image A / Image B vs Image 1 / Image 2) on 32 fresh targets
2) Unified Zero-Training Hybrid-IPS ({GDINO top-5} U {Isolated VLM box}) + Exact Latency & Token Accounting
   on strictly deduplicated MIG-Bench multi_view (n=32) and refer_grounding (n=24),
   plus Mirror(View1) robustness and 2 real qualitative visual case exports.

Designed to run in ~4-10 minutes on a single Colab GPU (L4/A100) and save all outputs to Google Drive.
"""

import collections
import json
import os
import pathlib
import random
import re
import time
import zipfile
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.stats import wilcoxon
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DATA_DIR = pathlib.Path("/content/mig_bench")
OUT_DIR = pathlib.Path("/content/stage3_out")
QUAL_DIR = OUT_DIR / "qualitative"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
QUAL_DIR.mkdir(parents=True, exist_ok=True)

MAX_SIDE = 448
MAX_NEW_TOKENS = 64


def download_mig_bench() -> List[dict]:
    json_path = DATA_DIR / "MIG_data.json"
    zip_path = DATA_DIR / "images.zip"
    marker = DATA_DIR / ".extracted"
    if not json_path.exists():
        print("Downloading MIG_data.json ...", flush=True)
        r = requests.get(
            "https://huggingface.co/datasets/Michael4933/MIG-Bench/resolve/main/MIG_data.json",
            timeout=60,
        )
        r.raise_for_status()
        json_path.write_bytes(r.content)
    if not marker.exists():
        if not zip_path.exists():
            print("Downloading MIG-Bench images.zip ...", flush=True)
            with requests.get(
                "https://huggingface.co/datasets/Michael4933/MIG-Bench/resolve/main/images.zip",
                stream=True,
                timeout=300,
            ) as r:
                r.raise_for_status()
                with open(zip_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
        print("Extracting images.zip ...", flush=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(DATA_DIR)
        marker.write_text("ok")
    return json.loads(json_path.read_text(encoding="utf-8"))


def resolve_image_path(rel_path: str) -> pathlib.Path:
    clean = rel_path.lstrip("./")
    for p in (
        DATA_DIR / "home" / "liyou" / "open_source" / clean,
        DATA_DIR / clean,
        DATA_DIR / clean.replace("MIG-Bench/", "", 1),
        DATA_DIR / "images" / clean.split("images/", 1)[-1],
    ):
        if p.exists():
            return p
    raise FileNotFoundError(f"Missing image: {rel_path}")


def load_resized(path: pathlib.Path, max_side: int = MAX_SIDE, mirror: bool = False) -> Image.Image:
    img = Image.open(path).convert("RGB")
    if mirror:
        img = ImageOps.mirror(img)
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


def parse_bbox_detailed(text: str, w: int, h: int) -> dict:
    patterns = [
        r'"bbox_2d"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]',
        r'\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]',
    ]
    nums = None
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            nums = [float(m.group(i)) for i in range(1, 5)]
            break
    if nums is None:
        return {"parsed": False, "raw_norm": None, "clipped": None, "ov_x": False, "ov_y": False}
    x1, y1, x2, y2 = nums[0] / w, nums[1] / h, nums[2] / w, nums[3] / h
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    ov_x = (x1 < 0.0) or (x2 > 1.0)
    ov_y = (y1 < 0.0) or (y2 > 1.0)
    clipped = [max(0.0, min(1.0, x1)), max(0.0, min(1.0, y1)), max(0.0, min(1.0, x2)), max(0.0, min(1.0, y2))]
    return {"parsed": True, "raw_norm": [x1, y1, x2, y2], "clipped": clipped, "ov_x": ov_x, "ov_y": ov_y}


def draw_som_boxes(img: Image.Image, boxes_norm: List[List[float]]) -> Image.Image:
    out = img.copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    palette = ["#ef4444", "#2563eb", "#16a34a", "#d97706", "#9333ea", "#0891b2"]
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except Exception:
        font = ImageFont.load_default()
    for idx, b in enumerate(boxes_norm):
        cid = idx + 1
        col = palette[idx % len(palette)]
        x1, y1, x2, y2 = int(round(b[0] * w)), int(round(b[1] * h)), int(round(b[2] * w)), int(round(b[3] * h))
        x1, y1 = max(1, min(w - 2, x1)), max(1, min(h - 2, y1))
        x2, y2 = max(x1 + 2, min(w - 1, x2)), max(y1 + 2, min(h - 1, y2))
        draw.rectangle([x1, y1, x2, y2], outline=col, width=2)
        tag = str(cid)
        tx = x1
        ty = max(0, y1 - 16) if y1 >= 16 else y1
        draw.rectangle([tx, ty, tx + 16, ty + 16], fill=col)
        draw.text((tx + 4, ty + 1), tag, fill="white", font=font)
    return out


def parse_choice_id(text: str, max_k: int) -> Optional[int]:
    m = re.search(r'"?(?:id|choice|number|box)"?\s*[:=]\s*([1-9])', text, re.I)
    if m and 1 <= int(m.group(1)) <= max_k:
        return int(m.group(1))
    nums = [int(x) for x in re.findall(r'\b([1-9])\b', text) if 1 <= int(x) <= max_k]
    return nums[-1] if nums else None


class QwenRunner:
    def __init__(self, model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct"):
        self.processor = AutoProcessor.from_pretrained(model_id, min_pixels=28 * 28, max_pixels=MAX_SIDE * MAX_SIDE)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
        if vram_gb >= 20.0:
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            self.quant_mode = str(dtype)
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_id, torch_dtype=dtype, device_map="auto"
            ).eval()
        else:
            from transformers import BitsAndBytesConfig
            qcfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
                llm_int8_skip_modules=["visual", "lm_head"],
            )
            self.quant_mode = "nf4_4bit_fp16_vis"
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_id,
                quantization_config=qcfg,
                torch_dtype=torch.float16,
                device_map="auto",
            ).eval()
        print(f"Loaded {model_id} ({self.quant_mode}) on VRAM={vram_gb:.1f}GB", flush=True)

    @torch.inference_mode()
    def generate(
        self,
        images: List[Image.Image],
        prompt: str,
        labels: Optional[List[str]] = None,
        max_new_tokens: int = MAX_NEW_TOKENS,
    ) -> Tuple[str, int, int, float]:
        content = []
        for idx, img in enumerate(images):
            if len(images) > 1:
                lbl = labels[idx] if labels is not None else f"Image {idx + 1}:"
                content.append({"type": "text", "text": lbl})
            content.append({"type": "image", "image": img})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=images, padding=True, return_tensors="pt").to(self.model.device)
        in_toks = int(inputs["input_ids"].shape[1])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_ids = self.model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        gen = out_ids[0, in_toks:]
        out_toks = int(gen.shape[0])
        txt = self.processor.tokenizer.decode(gen, skip_special_tokens=True).strip()
        return txt, in_toks, out_toks, dt


class GDINOProposer:
    def __init__(self, model_id: str = "IDEA-Research/grounding-dino-base"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device).eval()

    @torch.inference_mode()
    def propose(self, img: Image.Image, query: str, max_k: int = 5, threshold: float = 0.20) -> Tuple[List[List[float]], float]:
        clean_q = re.sub(r"[^a-zA-Z0-9\s]", " ", query.lower()).strip()
        if not clean_q:
            clean_q = "object"
        if not clean_q.endswith("."):
            clean_q = clean_q + "."
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        inputs = self.processor(images=img, text=clean_q, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        res = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=threshold,
            text_threshold=threshold,
            target_sizes=[(img.height, img.width)],
        )[0]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        w, h = img.size
        boxes = res["boxes"].detach().cpu().numpy()
        scores = res["scores"].detach().cpu().numpy()
        order = np.argsort(-scores)
        out = []
        for idx in order:
            x1, y1, x2, y2 = boxes[idx]
            bn = [
                max(0.0, min(1.0, float(x1 / w))),
                max(0.0, min(1.0, float(y1 / h))),
                max(0.0, min(1.0, float(x2 / w))),
                max(0.0, min(1.0, float(y2 / h))),
            ]
            area = max(0.0, bn[2] - bn[0]) * max(0.0, bn[3] - bn[1])
            if area < 0.001 or area > 0.92:
                continue
            if all(compute_iou(bn, prev) < 0.70 for prev in out):
                out.append(bn)
            if len(out) >= max_k:
                break
        return out, dt


def dedup_union(vlm_box: Optional[List[float]], gdino_boxes: List[List[float]], max_k: int = 6, iou_th: float = 0.65) -> List[List[float]]:
    pool: List[List[float]] = []
    if vlm_box is not None:
        area = max(0.0, vlm_box[2] - vlm_box[0]) * max(0.0, vlm_box[3] - vlm_box[1])
        if area > 0.001:
            pool.append(vlm_box)
    for b in gdino_boxes:
        if all(compute_iou(b, prev) < iou_th for prev in pool):
            pool.append(b)
        if len(pool) >= max_k:
            break
    return pool


def build_stage3_pairs(rows: List[dict]) -> Tuple[List[dict], List[dict]]:
    # Strictly deduplicate multi_view by (img0, img1) pair -> 32 unique pairs
    mv_seen = set()
    mv_pairs = []
    for r in rows:
        if r["task"] != "multi_view" or len(r["images"]) < 2:
            continue
        m_tgt = re.search(r"(\d+)(?:st|nd|rd|th) image", r["question"])
        if not m_tgt or int(m_tgt.group(1)) != 2:
            continue
        pair_key = (r["images"][0], r["images"][1])
        if pair_key in mv_seen:
            continue
        mv_seen.add(pair_key)
        mv_pairs.append({"ref_image": r["images"][0], "target_image": r["images"][1], "gt_box": r["answer"]})
        if len(mv_pairs) == 32:
            break

    # Strictly deduplicate refer_grounding by target_image -> 24 unique pairs
    rg_seen = set()
    rg_pairs = []
    for r in rows:
        if r["task"] != "refer_grounding" or len(r["images"]) != 2:
            continue
        if r["images"][1] in rg_seen:
            continue
        rg_seen.add(r["images"][1])
        rg_pairs.append({"ref_image": r["images"][0], "target_image": r["images"][1], "gt_box": r["answer"]})
        if len(rg_pairs) == 24:
            break
    return mv_pairs, rg_pairs


def run_label_counterbalance(qwen: QwenRunner, fresh_targets: List[dict], c0_recs_path: pathlib.Path) -> dict:
    """Test Image A / Image B labels on the exact 32 fresh targets to rule out numeral-label artifacts."""
    c0_by_id = {}
    if c0_recs_path.exists():
        for line in c0_recs_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("condition") == "C0_target_only" and rec.get("raw_nums") is not None:
                tw, th = rec["tgt_size"]
                rn = rec["raw_nums"]
                x1, x2 = sorted([rn[0] / tw, rn[2] / tw])
                y1, y2 = sorted([rn[1] / th, rn[3] / th])
                c0_by_id[rec["sample_id"]] = [x1, y1, x2, y2]

    results = {"C2_large_prefix_AB": [], "C3_large_suffix_AB": []}
    for item in fresh_targets:
        tid = item["id"]
        t_img = load_resized(resolve_image_path(item["target_path"]), MAX_SIDE)
        d_img = load_resized(resolve_image_path(item["distractor_path"]), MAX_SIDE).resize((448, 448), Image.BICUBIC)
        gt = item["gt_box"]

        for cond, imgs, lbls, tgt_lbl in [
            ("C2_large_prefix_AB", [d_img, t_img], ["Image A:", "Image B:"], "Image B"),
            ("C3_large_suffix_AB", [t_img, d_img], ["Image A:", "Image B:"], "Image A"),
        ]:
            prompt = (
                f'Locate "{item["expr"]}" in {tgt_lbl}. '
                'Output ONLY JSON: {"bbox_2d": [x1, y1, x2, y2]}.'
            )
            raw, in_t, out_t, dt = qwen.generate(imgs, prompt, labels=lbls, max_new_tokens=MAX_NEW_TOKENS)
            pd = parse_bbox_detailed(raw, t_img.width, t_img.height)
            iou = compute_iou(pd["clipped"], gt)
            dx = dy = None
            if pd["parsed"] and tid in c0_by_id:
                c0b = c0_by_id[tid]
                rb = pd["raw_norm"]
                dx = 0.5 * (rb[0] + rb[2]) - 0.5 * (c0b[0] + c0b[2])
                dy = 0.5 * (rb[1] + rb[3]) - 0.5 * (c0b[1] + c0b[3])
            results[cond].append({
                "id": tid,
                "iou": iou,
                "parsed": pd["parsed"],
                "ov_x": pd["ov_x"],
                "ov_y": pd["ov_y"],
                "dx": dx,
                "dy": dy,
                "raw_norm": pd["raw_norm"],
                "in_tokens": in_t,
                "out_tokens": out_t,
                "latency_s": dt,
            })

    summary = {}
    for cond, recs in results.items():
        parsed = [r for r in recs if r["parsed"]]
        dxs = [r["dx"] for r in parsed if r["dx"] is not None]
        dys = [r["dy"] for r in parsed if r["dy"] is not None]
        summary[cond] = {
            "n": len(recs),
            "parse_rate": float(np.mean([r["parsed"] for r in recs])),
            "acc_at_0.5": float(np.mean([r["iou"] >= 0.5 for r in recs])),
            "mean_iou": float(np.mean([r["iou"] for r in recs])),
            "overflow_x_rate": float(np.mean([r["ov_x"] for r in parsed])) if parsed else 0.0,
            "overflow_y_rate": float(np.mean([r["ov_y"] for r in parsed])) if parsed else 0.0,
            "unclipped_mean_dx_vs_C0": float(np.mean(dxs)) if dxs else None,
            "unclipped_mean_dy_vs_C0": float(np.mean(dys)) if dys else None,
        }

    # Paired Wilcoxon C2_AB vs C3_AB
    c2_map = {r["id"]: r for r in results["C2_large_prefix_AB"]}
    c3_map = {r["id"]: r for r in results["C3_large_suffix_AB"]}
    ious_2, ious_3, dys_diff = [], [], []
    for tid in sorted(c2_map):
        ious_2.append(c2_map[tid]["iou"])
        ious_3.append(c3_map[tid]["iou"])
        if c2_map[tid]["raw_norm"] is not None and c3_map[tid]["raw_norm"] is not None:
            y2 = 0.5 * (c2_map[tid]["raw_norm"][1] + c2_map[tid]["raw_norm"][3])
            y3 = 0.5 * (c3_map[tid]["raw_norm"][1] + c3_map[tid]["raw_norm"][3])
            dys_diff.append(y2 - y3)
    stats = {
        "miou_C2_vs_C3_diff": float(np.mean(np.array(ious_2) - np.array(ious_3))),
        "miou_C2_vs_C3_p": float(wilcoxon(np.array(ious_2) - np.array(ious_3)).pvalue),
        "dy_C2_minus_C3_mean": float(np.mean(dys_diff)) if dys_diff else None,
        "dy_C2_minus_C3_n": len(dys_diff),
        "dy_C2_minus_C3_p": float(wilcoxon(dys_diff).pvalue) if len(dys_diff) >= 5 else None,
    }
    return {"summary": summary, "stats": stats, "details": results}


def eval_hybrid_task(
    task_name: str,
    pairs: List[dict],
    qwen: QwenRunner,
    gdino: GDINOProposer,
    run_mirror: bool = False,
) -> dict:
    is_mv = task_name == "multi_view"
    records = []
    # Also time Joint & Target-First on first 16 samples or all samples cleanly
    for idx, p in enumerate(pairs):
        ref_img = load_resized(resolve_image_path(p["ref_image"]), MAX_SIDE)
        tgt_img = load_resized(resolve_image_path(p["target_image"]), MAX_SIDE)
        gt = p["gt_box"]

        # 1) Joint [Ref, Tgt] timing + score
        if is_mv:
            j_prompt = (
                'Image 1 has a red bounding box around the target object. '
                'Locate that exact same object in Image 2. Output ONLY JSON: {"bbox_2d": [x1, y1, x2, y2]}.'
            )
            tf_prompt = (
                'Image 2 has a red bounding box around the target object. '
                'Locate that exact same object in Image 1. Output ONLY JSON: {"bbox_2d": [x1, y1, x2, y2]}.'
            )
        else:
            j_prompt = (
                'Image 1 shows a reference object. Locate this same object in Image 2. '
                'Output ONLY JSON: {"bbox_2d": [x1, y1, x2, y2]}.'
            )
            tf_prompt = (
                'Image 2 shows a reference object. Locate this same object in Image 1. '
                'Output ONLY JSON: {"bbox_2d": [x1, y1, x2, y2]}.'
            )

        raw_j, in_j, out_j, dt_j = qwen.generate([ref_img, tgt_img], j_prompt)
        pd_j = parse_bbox_detailed(raw_j, tgt_img.width, tgt_img.height)
        iou_j = compute_iou(pd_j["clipped"], gt)

        raw_tf, in_tf, out_tf, dt_tf = qwen.generate([tgt_img, ref_img], tf_prompt)
        pd_tf = parse_bbox_detailed(raw_tf, tgt_img.width, tgt_img.height)
        iou_tf = compute_iou(pd_tf["clipped"], gt)

        # 2) Isolated Text-Bridge (Step 1: ref description, Step 2: isolated VLM box on Target)
        if is_mv:
            desc_prompt = (
                "Describe the object inside the red bounding box in this image in 6-12 words "
                "(mention category, color, and key appearance). Output ONLY the short description."
            )
            cat_prompt = (
                "What 1-2 word general object category is inside the red box? "
                "Output ONLY 1-2 lowercase words (e.g., person, bottle, chair, bowl)."
            )
        else:
            desc_prompt = (
                "Describe the main object in this image in 6-12 words "
                "(mention category, color, and key appearance). Output ONLY the short description."
            )
            cat_prompt = (
                "What 1-2 word general object category is the main object in this image? "
                "Output ONLY 1-2 lowercase words (e.g., person, bottle, chair, dog)."
            )

        desc, in_d, out_d, dt_d = qwen.generate([ref_img], desc_prompt, max_new_tokens=32)
        iso_vlm_prompt = f'Locate "{desc}" in this image. Output ONLY JSON: {{"bbox_2d": [x1, y1, x2, y2]}}.'
        raw_tb, in_tb, out_tb, dt_tb = qwen.generate([tgt_img], iso_vlm_prompt)
        pd_tb = parse_bbox_detailed(raw_tb, tgt_img.width, tgt_img.height)
        b_vlm = pd_tb["clipped"]
        iou_tb = compute_iou(b_vlm, gt)

        # 3) Category cue + Isolated GroundingDINO proposals
        cat, in_c, out_c, dt_c = qwen.generate([ref_img], cat_prompt, max_new_tokens=8)
        gd_boxes, dt_gd = gdino.propose(tgt_img, cat, max_k=5, threshold=0.20)
        if not gd_boxes:
            gd_boxes, dt_gd2 = gdino.propose(tgt_img, desc, max_k=5, threshold=0.15)
            dt_gd += dt_gd2

        # 4) Hybrid-IPS Proposal Union (0 prefix images!)
        hybrid_pool = dedup_union(b_vlm, gd_boxes, max_k=6, iou_th=0.65)
        rec_gdino = any(compute_iou(b, gt) >= 0.5 for b in gd_boxes)
        rec_hybrid = any(compute_iou(b, gt) >= 0.5 for b in hybrid_pool)

        # Deterministic shuffle of candidate IDs to eliminate candidate-ID position bias
        rng = random.Random(1000 + idx)
        order = list(range(len(hybrid_pool)))
        rng.shuffle(order)
        shuffled_pool = [hybrid_pool[i] for i in order]

        dt_sel = 0.0
        in_sel = 0
        out_sel = 0
        sel_id = None
        if len(shuffled_pool) == 0:
            pred_h = b_vlm
        elif len(shuffled_pool) == 1:
            pred_h = shuffled_pool[0]
            sel_id = 1
        else:
            marked = draw_som_boxes(tgt_img, shuffled_pool)
            k = len(shuffled_pool)
            if is_mv:
                sel_prompt = (
                    f"Image 1 has a red bounding box around a target object. "
                    f"Image 2 shows the same scene from another view with {k} numbered candidate boxes (1 to {k}). "
                    f"Which numbered box (1 to {k}) in Image 2 best matches the red-boxed object in Image 1? "
                    f"Output ONLY the single digit (1 to {k})."
                )
            else:
                sel_prompt = (
                    f"Image 1 shows a reference object. "
                    f"Image 2 has {k} numbered candidate boxes (1 to {k}). "
                    f"Which numbered box (1 to {k}) in Image 2 matches the object in Image 1? "
                    f"Output ONLY the single digit (1 to {k})."
                )
            raw_sel, in_sel, out_sel, dt_sel = qwen.generate([ref_img, marked], sel_prompt, max_new_tokens=16)
            sel_id = parse_choice_id(raw_sel, k)
            pred_h = shuffled_pool[sel_id - 1] if sel_id is not None else (b_vlm if b_vlm is not None else shuffled_pool[0])

        iou_h = compute_iou(pred_h, gt)

        # Optional Mirror(View1) stability test for multi_view
        mirror_info = {}
        if run_mirror:
            ref_mir = load_resized(resolve_image_path(p["ref_image"]), MAX_SIDE, mirror=True)
            if len(shuffled_pool) <= 1:
                sel_mir = sel_id
                pred_mir = pred_h
            else:
                marked = draw_som_boxes(tgt_img, shuffled_pool)
                raw_m, _, _, _ = qwen.generate([ref_mir, marked], sel_prompt, max_new_tokens=16)
                sel_mir = parse_choice_id(raw_m, len(shuffled_pool))
                pred_mir = shuffled_pool[sel_mir - 1] if sel_mir is not None else pred_h
            mirror_info = {
                "iou_mirror": compute_iou(pred_mir, gt),
                "same_id": (sel_mir == sel_id) and (sel_id is not None),
                "self_iou": compute_iou(pred_h, pred_mir) if (pred_h and pred_mir) else 0.0,
            }

        records.append({
            "id": idx,
            "ref_image": p["ref_image"],
            "target_image": p["target_image"],
            "gt_box": gt,
            "desc": desc,
            "cat": cat,
            "joint": {"iou": iou_j, "box": pd_j["clipped"], "raw_norm": pd_j["raw_norm"], "ov_y": pd_j["ov_y"], "in_tok": in_j, "out_tok": out_j, "lat_s": dt_j},
            "target_first": {"iou": iou_tf, "box": pd_tf["clipped"], "in_tok": in_tf, "out_tok": out_tf, "lat_s": dt_tf},
            "text_bridge": {"iou": iou_tb, "box": b_vlm, "in_tok": in_d + in_tb, "out_tok": out_d + out_tb, "lat_s": dt_d + dt_tb},
            "hybrid_ips": {
                "iou": iou_h,
                "box": pred_h,
                "n_gdino": len(gd_boxes),
                "n_pool": len(shuffled_pool),
                "pool": shuffled_pool,
                "sel_id": sel_id,
                "rec_gdino": rec_gdino,
                "rec_hybrid": rec_hybrid,
                "in_tok": in_d + in_tb + in_c + in_sel,
                "out_tok": out_d + out_tb + out_c + out_sel,
                "lat_s": dt_d + dt_tb + dt_c + dt_gd + dt_sel,
                "lat_gdino_s": dt_gd,
                "mirror": mirror_info,
            },
        })

    # Aggregate summary
    def agg(key):
        ious = [r[key]["iou"] for r in records]
        return {
            "n": len(records),
            "acc_at_0.5": float(np.mean([v >= 0.5 for v in ious])),
            "mean_iou": float(np.mean(ious)),
            "mean_in_tokens": float(np.mean([r[key]["in_tok"] for r in records])),
            "mean_out_tokens": float(np.mean([r[key]["out_tok"] for r in records])),
            "mean_latency_s": float(np.mean([r[key]["lat_s"] for r in records])),
        }

    rec_gd = [r["hybrid_ips"]["rec_gdino"] for r in records]
    rec_hy = [r["hybrid_ips"]["rec_hybrid"] for r in records]
    recalled_ious = [r["hybrid_ips"]["iou"] for r in records if r["hybrid_ips"]["rec_hybrid"]]

    summary = {
        "Joint": agg("joint"),
        "Target_First": agg("target_first"),
        "Text_Bridge": agg("text_bridge"),
        "Hybrid_IPS": agg("hybrid_ips"),
        "Hybrid_decomposition": {
            "gdino_recall_at_0.5": float(np.mean(rec_gd)),
            "hybrid_recall_at_0.5": float(np.mean(rec_hy)),
            "sel_acc_given_recalled": float(np.mean([v >= 0.5 for v in recalled_ious])) if recalled_ious else 0.0,
            "mean_pool_size": float(np.mean([r["hybrid_ips"]["n_pool"] for r in records])),
            "single_cand_bypass_rate": float(np.mean([r["hybrid_ips"]["n_pool"] == 1 for r in records])),
            "mean_gdino_latency_s": float(np.mean([r["hybrid_ips"]["lat_gdino_s"] for r in records])),
        },
    }
    if run_mirror:
        summary["Hybrid_mirror"] = {
            "acc_at_0.5": float(np.mean([r["hybrid_ips"]["mirror"]["iou_mirror"] >= 0.5 for r in records])),
            "mean_iou": float(np.mean([r["hybrid_ips"]["mirror"]["iou_mirror"] for r in records])),
            "same_candidate_rate": float(np.mean([r["hybrid_ips"]["mirror"]["same_id"] for r in records])),
            "mean_self_iou": float(np.mean([r["hybrid_ips"]["mirror"]["self_iou"] for r in records])),
        }

    # Export up to 3 illustrative qualitative cases where Hybrid-IPS succeeds and Joint fails (for CVPR paper Fig!)
    if is_mv:
        wins = [r for r in records if r["hybrid_ips"]["iou"] >= 0.55 and r["joint"]["iou"] < 0.20 and r["hybrid_ips"]["n_pool"] >= 3]
        wins.sort(key=lambda r: (r["hybrid_ips"]["iou"] - r["text_bridge"]["iou"], r["hybrid_ips"]["iou"]), reverse=True)
        for rank, r in enumerate(wins[:3]):
            ref_img = load_resized(resolve_image_path(r["ref_image"]), MAX_SIDE)
            tgt_img = load_resized(resolve_image_path(r["target_image"]), MAX_SIDE)
            marked = draw_som_boxes(tgt_img, r["hybrid_ips"]["pool"])
            ref_img.save(QUAL_DIR / f"mv_case{rank}_ref.png")
            tgt_img.save(QUAL_DIR / f"mv_case{rank}_tgt.png")
            marked.save(QUAL_DIR / f"mv_case{rank}_som.png")
            (QUAL_DIR / f"mv_case{rank}_meta.json").write_text(json.dumps(r, indent=2), encoding="utf-8")

    return {"summary": summary, "details": records}


def main():
    t0 = time.time()
    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", flush=True)
    rows = download_mig_bench()
    mv_pairs, rg_pairs = build_stage3_pairs(rows)
    print(f"Loaded pairs: multi_view={len(mv_pairs)}, refer_grounding={len(rg_pairs)}", flush=True)

    import sys
    sys.path.insert(0, "/tmp")
    import gdrive

    gdrive.download("visual_grounding_pilot/discriminating/fresh_targets_32.json", "/content/fresh_targets_32.json")
    gdrive.download("visual_grounding_pilot/discriminating/qwen_disc_recs.jsonl", "/content/qwen_disc_recs.jsonl")
    fresh_targets = json.loads(pathlib.Path("/content/fresh_targets_32.json").read_text(encoding="utf-8"))

    qwen = QwenRunner("Qwen/Qwen2.5-VL-7B-Instruct")

    print("\n=== Part 1: Label Counterbalance (Image A / B) on 32 fresh targets ===", flush=True)
    ab_res = run_label_counterbalance(qwen, fresh_targets, pathlib.Path("/content/qwen_disc_recs.jsonl"))
    ab_res["meta"] = {"gpu": torch.cuda.get_device_name(0), "quant_mode": qwen.quant_mode}
    (OUT_DIR / "label_ab_control.json").write_text(json.dumps(ab_res, indent=2), encoding="utf-8")
    print("Label A/B Summary:", json.dumps(ab_res["summary"], indent=2), flush=True)
    print("Label A/B Stats:", json.dumps(ab_res["stats"], indent=2), flush=True)

    print("\n=== Part 2: Loading GroundingDINO-Base for Hybrid-IPS ===", flush=True)
    gdino = GDINOProposer("IDEA-Research/grounding-dino-base")

    print("\n=== Part 2A: Hybrid-IPS on multi_view (n=32 unique pairs + Mirror) ===", flush=True)
    mv_res = eval_hybrid_task("multi_view", mv_pairs, qwen, gdino, run_mirror=True)
    mv_res["meta"] = {"gpu": torch.cuda.get_device_name(0), "quant_mode": qwen.quant_mode}
    (OUT_DIR / "stage3_hybrid_multiview.json").write_text(json.dumps(mv_res, indent=2), encoding="utf-8")
    print("Multi-View Summary:", json.dumps(mv_res["summary"], indent=2), flush=True)

    print("\n=== Part 2B: Hybrid-IPS on refer_grounding (n=24 unique pairs) ===", flush=True)
    rg_res = eval_hybrid_task("refer_grounding", rg_pairs, qwen, gdino, run_mirror=False)
    rg_res["meta"] = {"gpu": torch.cuda.get_device_name(0), "quant_mode": qwen.quant_mode}
    (OUT_DIR / "stage3_hybrid_refer.json").write_text(json.dumps(rg_res, indent=2), encoding="utf-8")
    print("Refer-Grounding Summary:", json.dumps(rg_res["summary"], indent=2), flush=True)

    # Upload all outputs to Google Drive
    gdrive.mkdir("visual_grounding_pilot/stage3")
    gdrive.mkdir("visual_grounding_pilot/stage3/qualitative")
    for p in OUT_DIR.glob("*.json"):
        gdrive.upload(str(p), f"visual_grounding_pilot/stage3/{p.name}")
    for p in QUAL_DIR.glob("*"):
        gdrive.upload(str(p), f"visual_grounding_pilot/stage3/qualitative/{p.name}")
    print(f"\nALL DONE in {(time.time() - t0) / 60:.1f} min! Uploaded to Google Drive.", flush=True)


if __name__ == "__main__":
    main()
