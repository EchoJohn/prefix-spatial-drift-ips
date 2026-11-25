"""Multi-Image & Cross-View Visual Grounding Diagnostic & Mitigation Pilot on MIG-Bench.

Tests four clean, independent-scene subsets of MIG-Bench with a real native-grounding VLM
(Qwen2.5-VL-7B-Instruct on >=20GB GPU, fallback Qwen2.5-VL-3B-Instruct):
  1. group_grounding (n=48 distinct image groups):
     - C0_single_oracle, C1_joint_explicit, C2_joint_slot1, C3_joint_slot4,
       C4_joint_mirror_distractors, C5_target_locked_decode (TL-VAM)
  2. common_object (n=40 distinct image groups with off-center support objects):
     - CO_orig, CO_mirror_support, CO_target_first, CO_target_locked_decode, CO_semantic_bridge
  3. refer_grounding (n=48 distinct target images):
     - RG_orig, RG_mirror_ref, RG_target_first, RG_wrong_ref, RG_target_locked_decode, RG_semantic_bridge
  4. multi_view (n=40 distinct image sets):
     - MV_orig, MV_mirror_view1, MV_target_first, MV_target_locked_decode, MV_semantic_bridge

All outputs, raw predictions, parsed boxes, IoUs, coordinate shifts, and timings are saved to
/content/mig_pilot_out/results.json and predictions.jsonl for full reproducibility.
"""

import collections
import json
import math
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
from PIL import Image, ImageOps
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DATA_DIR = pathlib.Path("/content/mig_bench")
OUT_DIR = pathlib.Path("/content/mig_pilot_out")
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth")
MAX_SIDE = 448


def download_mig_bench() -> List[dict]:
    json_path = DATA_DIR / "MIG_data.json"
    zip_path = DATA_DIR / "images.zip"
    img_marker = DATA_DIR / ".extracted"

    if not json_path.exists():
        print("Downloading MIG_data.json ...", flush=True)
        r = requests.get(
            "https://huggingface.co/datasets/Michael4933/MIG-Bench/resolve/main/MIG_data.json",
            timeout=60,
        )
        r.raise_for_status()
        json_path.write_bytes(r.content)

    if not img_marker.exists():
        if not zip_path.exists():
            print("Downloading MIG-Bench images.zip (~1GB) ...", flush=True)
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
        img_marker.write_text("ok")

    return json.loads(json_path.read_text(encoding="utf-8"))


def resolve_image_path(rel_path: str) -> pathlib.Path:
    # Example in MIG_data.json: './MIG-Bench/images/group_grounding/sa_6136360.jpg'
    clean = rel_path.lstrip("./")
    candidates = [
        DATA_DIR / "home" / "liyou" / "open_source" / clean,
        DATA_DIR / clean,
        DATA_DIR / clean.replace("MIG-Bench/", "", 1),
        DATA_DIR / "images" / clean.split("images/", 1)[-1],
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find image for {rel_path}; tried {candidates}")


def load_resized_image(path: pathlib.Path, mirror: bool = False) -> Image.Image:
    img = Image.open(path).convert("RGB")
    if mirror:
        img = ImageOps.mirror(img)
    w, h = img.size
    scale = min(MAX_SIDE / max(w, h), 1.0)
    new_w = max(28, int(round((w * scale) / 28.0)) * 28)
    new_h = max(28, int(round((h * scale) / 28.0)) * 28)
    if (new_w, new_h) != (w, h):
        img = img.resize((new_w, new_h), Image.BICUBIC)
    return img


def compute_iou(box_a: Optional[List[float]], box_b: List[float]) -> float:
    if box_a is None or len(box_a) != 4:
        return 0.0
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 1e-8 else 0.0


def parse_bbox(text: str, target_w: int, target_h: int, coord_mode: str = "pixel") -> Optional[List[float]]:
    """Extract first [x1, y1, x2, y2] box and normalize to [0, 1]."""
    patterns = [
        r'"bbox_2d"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]',
        r'\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]',
        r'\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)\s*,\s*\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)',
    ]
    nums = None
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            nums = [float(m.group(i)) for i in range(1, 5)]
            break
    if nums is None:
        return None
    x1, y1, x2, y2 = nums
    if coord_mode == "pixel":
        x1, y1, x2, y2 = x1 / target_w, y1 / target_h, x2 / target_w, y2 / target_h
    elif coord_mode == "norm1000":
        x1, y1, x2, y2 = x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0
    # Ensure valid order and clamp
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    x1, y1 = max(0.0, min(1.0, x1)), max(0.0, min(1.0, y1))
    x2, y2 = max(0.0, min(1.0, x2)), max(0.0, min(1.0, y2))
    return [x1, y1, x2, y2]


def find_image_token_spans(input_ids_1d: torch.Tensor, vision_start_id: int, vision_end_id: int) -> List[Tuple[int, int]]:
    """Return list of (start, end) inclusive indices for each image's visual token block."""
    starts = (input_ids_1d == vision_start_id).nonzero(as_tuple=True)[0].tolist()
    ends = (input_ids_1d == vision_end_id).nonzero(as_tuple=True)[0].tolist()
    assert len(starts) == len(ends), f"Mismatched vision delimiters: {starts} vs {ends}"
    return list(zip(starts, ends))


class QwenGroundingRunner:
    def __init__(self, model_id: str):
        self.model_id = model_id
        print(f"Loading {model_id} ...", flush=True)
        self.processor = AutoProcessor.from_pretrained(
            model_id, min_pixels=28 * 28, max_pixels=MAX_SIDE * MAX_SIDE
        )
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=dtype, device_map="auto"
        ).eval()
        tok = self.processor.tokenizer
        self.vision_start_id = tok.convert_tokens_to_ids("<|vision_start|>")
        self.vision_end_id = tok.convert_tokens_to_ids("<|vision_end|>")
        self.image_pad_id = tok.convert_tokens_to_ids("<|image_pad|>")
        print(
            f"Loaded {model_id} ({dtype}); vision_start={self.vision_start_id}, "
            f"vision_end={self.vision_end_id}, image_pad={self.image_pad_id}",
            flush=True,
        )

    def _build_inputs(self, images: List[Image.Image], prompt_text: str):
        content = []
        for idx, img in enumerate(images):
            if len(images) > 1:
                content.append({"type": "text", "text": f"Image {idx + 1}:"})
            content.append({"type": "image", "image": img})
        content.append({"type": "text", "text": prompt_text})
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text], images=images, padding=True, return_tensors="pt"
        ).to(self.model.device)
        return inputs

    @torch.inference_mode()
    def generate_standard(self, images: List[Image.Image], prompt_text: str, max_new_tokens: int = 48) -> str:
        inputs = self._build_inputs(images, prompt_text)
        out_ids = self.model.generate(
            **inputs, do_sample=False, max_new_tokens=max_new_tokens
        )
        gen = out_ids[0, inputs["input_ids"].shape[1]:]
        return self.processor.tokenizer.decode(gen, skip_special_tokens=True).strip()

    @torch.inference_mode()
    def generate_target_locked(
        self,
        images: List[Image.Image],
        prompt_text: str,
        target_image_idx: int,
        max_new_tokens: int = 48,
        mask_non_target: bool = True,
    ) -> str:
        """Single-pass Target-Locked Visual Attention Masking (TL-VAM).

        Step 1 (Prefill): All images and prompt tokens attend normally into KV cache so cross-image
        correspondence is fused into target-image and prompt hidden states.
        Step 2 (Coordinate Decode): Mask out all visual <|image_pad|> tokens belonging to non-target
        images (j != target_image_idx) in the decoding attention_mask, while keeping target image
        tokens, vision delimiters, and all text/query tokens fully visible.
        """
        inputs = self._build_inputs(images, prompt_text)
        input_ids = inputs["input_ids"]
        spans = find_image_token_spans(input_ids[0], self.vision_start_id, self.vision_end_id)
        assert len(spans) == len(images), f"Expected {len(images)} image spans, got {len(spans)}"

        # 1) Full-context prefill (all images visible to each other & prompt)
        prefill_len = input_ids.shape[1]
        cache_position = torch.arange(prefill_len, device=input_ids.device)
        prefill_inputs = self.model.prepare_inputs_for_generation(
            input_ids=input_ids,
            attention_mask=inputs["attention_mask"],
            pixel_values=inputs.get("pixel_values"),
            image_grid_thw=inputs.get("image_grid_thw"),
            cache_position=cache_position,
            use_cache=True,
        )
        prefill_out = self.model(**prefill_inputs)
        past_key_values = prefill_out.past_key_values
        next_token = prefill_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

        # Build decode attention mask: mask out non-target image_pad tokens
        decode_mask = inputs["attention_mask"].clone()
        if mask_non_target:
            for img_idx, (s, e) in enumerate(spans):
                if img_idx != target_image_idx:
                    decode_mask[:, s + 1 : e] = 0

        eos_ids = self.model.generation_config.eos_token_id
        eos_set = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids)

        full_ids = torch.cat([input_ids, next_token], dim=1)
        generated = [next_token.item()]
        cur_pos = prefill_len

        if generated[-1] not in eos_set:
            for _ in range(max_new_tokens - 1):
                decode_mask = torch.cat(
                    [decode_mask, torch.ones((1, 1), dtype=decode_mask.dtype, device=decode_mask.device)],
                    dim=1,
                )
                step_inputs = self.model.prepare_inputs_for_generation(
                    input_ids=full_ids,
                    attention_mask=decode_mask,
                    past_key_values=past_key_values,
                    cache_position=torch.tensor([cur_pos], device=input_ids.device),
                    use_cache=True,
                )
                step_out = self.model(**step_inputs)
                past_key_values = step_out.past_key_values
                next_token = step_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                tok_id = next_token.item()
                generated.append(tok_id)
                full_ids = torch.cat([full_ids, next_token], dim=1)
                cur_pos += 1
                if tok_id in eos_set:
                    break

        return self.processor.tokenizer.decode(generated, skip_special_tokens=True).strip()


def build_pilot_samples(rows: List[dict]) -> Dict[str, List[dict]]:
    # 1) group_grounding: 48 distinct 4-image groups, balanced across slots 0..3
    gg_by_slot = collections.defaultdict(list)
    seen_gg_groups = set()
    for row in rows:
        if row["task"] != "group_grounding" or len(row["images"]) != 4:
            continue
        grp = tuple(row["images"])
        if grp in seen_gg_groups:
            continue
        m_slot = re.search(r"in the (\w+) image", row.get("additional_info", ""), re.I)
        m_expr = re.search(r"<\|object_ref_start\|>(.*?)<\|object_ref_end\|>", row["question"])
        if not m_slot or not m_expr or m_slot.group(1).lower() not in ORDINALS[:4]:
            continue
        slot = ORDINALS.index(m_slot.group(1).lower())
        seen_gg_groups.add(grp)
        gg_by_slot[slot].append({
            "images": row["images"],
            "target_idx": slot,
            "expr": m_expr.group(1).strip(),
            "gt_box": row["answer"],
        })
    gg_samples = []
    for slot in range(4):
        gg_samples.extend(gg_by_slot[slot][:12])
    # Top up to 48 from remaining distinct groups if any slot had < 12
    used_gg = {tuple(x["images"]) for x in gg_samples}
    for slot in range(4):
        for item in gg_by_slot[slot][12:]:
            if len(gg_samples) >= 48:
                break
            if tuple(item["images"]) not in used_gg:
                gg_samples.append(item)
                used_gg.add(tuple(item["images"]))

    # 2) common_object: 40 distinct 4-image groups (20 most left-biased + 20 most right-biased support x)
    co_groups = collections.defaultdict(list)
    for row in rows:
        if row["task"] != "common_object" or len(row["images"]) != 4:
            continue
        m = re.search(r"(\d+)(?:st|nd|rd|th) image", row["question"])
        if m:
            co_groups[tuple(row["images"])].append((int(m.group(1)) - 1, row))
    co_all = []
    for imgs, entries in sorted(co_groups.items()):
        if len(entries) != 4:
            continue
        by_idx = {idx: r for idx, r in entries}
        if set(by_idx.keys()) != {0, 1, 2, 3}:
            continue
        sup_xcs = [0.5 * (by_idx[i]["answer"][0] + by_idx[i]["answer"][2]) for i in (0, 1, 2)]
        mean_sup_x = float(np.mean(sup_xcs))
        co_all.append({
            "support_images": [imgs[0], imgs[1], imgs[2]],
            "target_image": imgs[3],
            "gt_box": by_idx[3]["answer"],
            "support_boxes": [by_idx[i]["answer"] for i in (0, 1, 2)],
            "mean_sup_x": mean_sup_x,
            "category_hint": pathlib.Path(imgs[0]).parent.name,
        })
    co_all.sort(key=lambda x: x["mean_sup_x"])
    co_samples = co_all[:20] + co_all[-20:]

    # 3) refer_grounding: 48 distinct target images
    rg_all = [r for r in rows if r["task"] == "refer_grounding" and len(r["images"]) == 2]
    rg_samples = []
    seen_rg = set()
    for r in rg_all:
        if r["images"][1] in seen_rg:
            continue
        seen_rg.add(r["images"][1])
        rg_samples.append({
            "ref_image": r["images"][0],
            "target_image": r["images"][1],
            "gt_box": r["answer"],
        })
        if len(rg_samples) == 48:
            break

    # 4) multi_view: 40 distinct image sets (use Image 0 with red box as ref, Image 1 as target)
    mv_seen = set()
    mv_samples = []
    for r in rows:
        if r["task"] != "multi_view" or len(r["images"]) < 2:
            continue
        m_tgt = re.search(r"(\d+)(?:st|nd|rd|th) image", r["question"])
        m_ref_box = re.search(r"\((\d+),(\d+)\),\((\d+),(\d+)\)", r["question"])
        if not m_tgt or int(m_tgt.group(1)) != 2:
            continue
        key = tuple(r["images"])
        if key in mv_seen:
            continue
        mv_seen.add(key)
        ref_box = (
            [int(m_ref_box.group(i)) / 1000.0 for i in range(1, 5)]
            if m_ref_box
            else None
        )
        mv_samples.append({
            "ref_image": r["images"][0],
            "target_image": r["images"][1],
            "ref_box": ref_box,
            "gt_box": r["answer"],
        })
        if len(mv_samples) == 40:
            break

    return {
        "group_grounding": gg_samples,
        "common_object": co_samples,
        "refer_grounding": rg_samples,
        "multi_view": mv_samples,
    }


def summarize_metrics(records: List[dict]) -> dict:
    ious = [r["iou"] for r in records]
    valid = [r["pred_box"] is not None for r in records]
    acc50 = [r["iou"] >= 0.5 for r in records]
    return {
        "n": len(records),
        "valid_rate": float(np.mean(valid)) if records else 0.0,
        "acc_at_0.5": float(np.mean(acc50)) if records else 0.0,
        "mean_iou": float(np.mean(ious)) if records else 0.0,
    }


def main():
    t0 = time.time()
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"Device: {gpu_name} ({vram_gb:.1f} GB VRAM)", flush=True)

    model_id = "Qwen/Qwen2.5-VL-7B-Instruct" if vram_gb >= 20.0 else "Qwen/Qwen2.5-VL-3B-Instruct"
    rows = download_mig_bench()
    samples = build_pilot_samples(rows)
    print(
        "Sample counts:", {k: len(v) for k, v in samples.items()}, flush=True
    )

    runner = QwenGroundingRunner(model_id)

    # ---- Coordinate Convention Sanity Check on 3 single-image targets ----
    print("\n=== Coordinate Convention Sanity Check ===", flush=True)
    pixel_ious, norm_ious = [], []
    for idx in range(3):
        s = samples["group_grounding"][idx]
        t_img = load_resized_image(resolve_image_path(s["images"][s["target_idx"]]))
        prompt = (
            f'Locate "{s["expr"]}" in this image. '
            'Output ONLY JSON: {"bbox_2d": [x1, y1, x2, y2]}.'
        )
        raw = runner.generate_standard([t_img], prompt)
        b_pix = parse_bbox(raw, t_img.width, t_img.height, "pixel")
        b_n1k = parse_bbox(raw, t_img.width, t_img.height, "norm1000")
        i_pix = compute_iou(b_pix, s["gt_box"])
        i_n1k = compute_iou(b_n1k, s["gt_box"])
        pixel_ious.append(i_pix)
        norm_ious.append(i_n1k)
        print(
            f"  Sanity {idx}: size=({t_img.width},{t_img.height}) raw={raw!r} "
            f"gt={[round(v,3) for v in s['gt_box']]} iou_pixel={i_pix:.3f} iou_1000={i_n1k:.3f}",
            flush=True,
        )
    coord_mode = "pixel" if np.mean(pixel_ious) >= np.mean(norm_ious) else "norm1000"
    print(f"Selected coord_mode = {coord_mode}", flush=True)

    # Also quick TL-VAM smoke test: verify unmasked matches generate() bit-for-bit!
    s0 = samples["group_grounding"][0]
    imgs0 = [load_resized_image(resolve_image_path(p)) for p in s0["images"]]
    p0 = f'Locate "{s0["expr"]}" in Image {s0["target_idx"]+1}. Output ONLY JSON: {{"bbox_2d": [x1, y1, x2, y2]}}.'
    std_raw = runner.generate_standard(imgs0, p0)
    unmasked_raw = runner.generate_target_locked(imgs0, p0, target_image_idx=s0["target_idx"], mask_non_target=False)
    tl_raw = runner.generate_target_locked(imgs0, p0, target_image_idx=s0["target_idx"], mask_non_target=True)
    print(f"Smoke standard:  {std_raw!r}", flush=True)
    print(f"Smoke unmasked:  {unmasked_raw!r} (exact_match={std_raw == unmasked_raw})", flush=True)
    print(f"Smoke TL-VAM:    {tl_raw!r}", flush=True)
    if std_raw != unmasked_raw:
        raise RuntimeError(f"Unmasked TL-VAM loop diverged from model.generate()! {std_raw!r} vs {unmasked_raw!r}")

    all_preds = []
    summary = {
        "model": model_id,
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "coord_mode": coord_mode,
        "max_side": MAX_SIDE,
        "sample_counts": {k: len(v) for k, v in samples.items()},
        "tasks": {},
    }

    def run_eval(task: str, cond: str, sample_id: int, images: List[Image.Image], target_idx: int, prompt: str, gt_box: List[float], use_tl_vam: bool = False, extra: Optional[dict] = None) -> dict:
        if use_tl_vam:
            raw = runner.generate_target_locked(images, prompt, target_image_idx=target_idx)
        else:
            raw = runner.generate_standard(images, prompt)
        t_img = images[target_idx]
        pred_box = parse_bbox(raw, t_img.width, t_img.height, coord_mode)
        iou = compute_iou(pred_box, gt_box)
        rec = {
            "task": task,
            "condition": cond,
            "sample_id": sample_id,
            "target_idx": target_idx,
            "raw": raw,
            "pred_box": pred_box,
            "gt_box": gt_box,
            "iou": iou,
        }
        if extra:
            rec.update(extra)
        all_preds.append(rec)
        return rec

    # ============================================================
    # TASK 1: group_grounding (n=48)
    # ============================================================
    print("\n=== Running Task 1: group_grounding (n=48) ===", flush=True)
    gg_res = collections.defaultdict(list)
    for i, s in enumerate(samples["group_grounding"]):
        paths = [resolve_image_path(p) for p in s["images"]]
        imgs = [load_resized_image(p) for p in paths]
        t_idx = s["target_idx"]
        t_img = imgs[t_idx]
        expr = s["expr"]
        gt = s["gt_box"]

        # C0: Single-image oracle
        gg_res["C0_single_oracle"].append(
            run_eval(
                "group_grounding", "C0_single_oracle", i, [t_img], 0,
                f'Locate "{expr}" in this image. Output ONLY JSON: {{"bbox_2d": [x1, y1, x2, y2]}}.',
                gt,
            )
        )
        # C1: Joint explicit target (original slot)
        p_exp = f'Locate "{expr}" in Image {t_idx + 1}. Output ONLY JSON: {{"bbox_2d": [x1, y1, x2, y2]}}.'
        gg_res["C1_joint_explicit"].append(
            run_eval("group_grounding", "C1_joint_explicit", i, imgs, t_idx, p_exp, gt)
        )
        # C2: Target moved to slot 0 (Image 1)
        others = [imgs[j] for j in range(4) if j != t_idx]
        imgs_s1 = [t_img] + others
        gg_res["C2_joint_slot1"].append(
            run_eval(
                "group_grounding", "C2_joint_slot1", i, imgs_s1, 0,
                f'Locate "{expr}" in Image 1. Output ONLY JSON: {{"bbox_2d": [x1, y1, x2, y2]}}.',
                gt,
            )
        )
        # C3: Target moved to slot 3 (Image 4)
        imgs_s4 = others + [t_img]
        gg_res["C3_joint_slot4"].append(
            run_eval(
                "group_grounding", "C3_joint_slot4", i, imgs_s4, 3,
                f'Locate "{expr}" in Image 4. Output ONLY JSON: {{"bbox_2d": [x1, y1, x2, y2]}}.',
                gt,
            )
        )
        # C4: Mirror ONLY the 3 distractor images (target untouched)
        imgs_mir = [
            imgs[j] if j == t_idx else ImageOps.mirror(imgs[j]) for j in range(4)
        ]
        gg_res["C4_joint_mirror_distractors"].append(
            run_eval("group_grounding", "C4_joint_mirror_distractors", i, imgs_mir, t_idx, p_exp, gt)
        )
        # C5: Target-Locked Visual Attention Masking (TL-VAM) on exact C1 input
        gg_res["C5_target_locked_decode"].append(
            run_eval("group_grounding", "C5_target_locked_decode", i, imgs, t_idx, p_exp, gt, use_tl_vam=True)
        )
        if (i + 1) % 12 == 0:
            print(f"  group_grounding {i+1}/{len(samples['group_grounding'])} done ({time.time()-t0:.0f}s)", flush=True)

    summary["tasks"]["group_grounding"] = {k: summarize_metrics(v) for k, v in gg_res.items()}
    (OUT_DIR / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("group_grounding summary:", json.dumps(summary["tasks"]["group_grounding"], indent=2), flush=True)

    # ============================================================
    # TASK 2: common_object (n=40)
    # ============================================================
    print("\n=== Running Task 2: common_object (n=40) ===", flush=True)
    co_res = collections.defaultdict(list)
    co_pulls = []
    for i, s in enumerate(samples["common_object"]):
        sup_imgs = [load_resized_image(resolve_image_path(p)) for p in s["support_images"]]
        sup_mir = [ImageOps.mirror(im) for im in sup_imgs]
        t_img = load_resized_image(resolve_image_path(s["target_image"]))
        gt = s["gt_box"]

        p_last = (
            "These 4 images share one object category in common. "
            'Locate that common object in Image 4. Output ONLY JSON: {"bbox_2d": [x1, y1, x2, y2]}.'
        )
        r_orig = run_eval(
            "common_object", "CO_orig", i, sup_imgs + [t_img], 3, p_last, gt,
            extra={"mean_sup_x": s["mean_sup_x"]},
        )
        co_res["CO_orig"].append(r_orig)

        r_mir = run_eval(
            "common_object", "CO_mirror_support", i, sup_mir + [t_img], 3, p_last, gt,
            extra={"mean_sup_x": s["mean_sup_x"]},
        )
        co_res["CO_mirror_support"].append(r_mir)

        if r_orig["pred_box"] is not None and r_mir["pred_box"] is not None:
            dx_pred = 0.5 * (r_mir["pred_box"][0] + r_mir["pred_box"][2]) - 0.5 * (r_orig["pred_box"][0] + r_orig["pred_box"][2])
            dx_sup = (1.0 - s["mean_sup_x"]) - s["mean_sup_x"]
            signed_pull = dx_pred * (1.0 if dx_sup > 0 else -1.0)
            co_pulls.append({"dx_pred": dx_pred, "dx_sup": dx_sup, "signed_pull": signed_pull})

        # Causal order asymmetry: Target at Image 1
        p_first = (
            "These 4 images share one object category in common. "
            'Locate that common object in Image 1. Output ONLY JSON: {"bbox_2d": [x1, y1, x2, y2]}.'
        )
        co_res["CO_target_first"].append(
            run_eval("common_object", "CO_target_first", i, [t_img] + sup_imgs, 0, p_first, gt)
        )

        # TL-VAM on exact CO_orig input
        co_res["CO_target_locked_decode"].append(
            run_eval("common_object", "CO_target_locked_decode", i, sup_imgs + [t_img], 3, p_last, gt, use_tl_vam=True)
        )

        # Two-pass Semantic-Bridge Isolation
        desc = runner.generate_standard(
            sup_imgs + [t_img],
            "These 4 images share one object category in common. Name that common object in 2 to 5 words only.",
            max_new_tokens=20,
        )
        co_res["CO_semantic_bridge"].append(
            run_eval(
                "common_object", "CO_semantic_bridge", i, [t_img], 0,
                f'Locate "{desc}" in this image. Output ONLY JSON: {{"bbox_2d": [x1, y1, x2, y2]}}.',
                gt, extra={"bridge_desc": desc},
            )
        )
        if (i + 1) % 10 == 0:
            print(f"  common_object {i+1}/{len(samples['common_object'])} done ({time.time()-t0:.0f}s)", flush=True)

    co_summary = {k: summarize_metrics(v) for k, v in co_res.items()}
    if co_pulls:
        pulls_arr = np.array([x["signed_pull"] for x in co_pulls])
        dx_p = np.array([x["dx_pred"] for x in co_pulls])
        dx_s = np.array([x["dx_sup"] for x in co_pulls])
        corr = float(np.corrcoef(dx_p, dx_s)[0, 1]) if np.std(dx_p) > 1e-8 else 0.0
        co_summary["mirror_geometry_stats"] = {
            "n_valid_pairs": len(co_pulls),
            "mean_signed_pull": float(np.mean(pulls_arr)),
            "mean_abs_shift": float(np.mean(np.abs(dx_p))),
            "frac_positive_pull": float(np.mean(pulls_arr > 0.005)),
            "pearson_r": corr,
        }
    summary["tasks"]["common_object"] = co_summary
    (OUT_DIR / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("common_object summary:", json.dumps(co_summary, indent=2), flush=True)

    # ============================================================
    # TASK 3: refer_grounding (n=48)
    # ============================================================
    print("\n=== Running Task 3: refer_grounding (n=48) ===", flush=True)
    rg_res = collections.defaultdict(list)
    rg_list = samples["refer_grounding"]
    for i, s in enumerate(rg_list):
        ref_img = load_resized_image(resolve_image_path(s["ref_image"]))
        ref_mir = ImageOps.mirror(ref_img)
        wrong_ref_img = load_resized_image(resolve_image_path(rg_list[(i + 17) % len(rg_list)]["ref_image"]))
        t_img = load_resized_image(resolve_image_path(s["target_image"]))
        gt = s["gt_box"]

        p_ref_first = (
            "Find and locate the object shown in Image 1 inside Image 2. "
            'Output ONLY JSON: {"bbox_2d": [x1, y1, x2, y2]}.'
        )
        rg_res["RG_orig"].append(
            run_eval("refer_grounding", "RG_orig", i, [ref_img, t_img], 1, p_ref_first, gt)
        )
        rg_res["RG_mirror_ref"].append(
            run_eval("refer_grounding", "RG_mirror_ref", i, [ref_mir, t_img], 1, p_ref_first, gt)
        )
        p_tgt_first = (
            "Find and locate the object shown in Image 2 inside Image 1. "
            'Output ONLY JSON: {"bbox_2d": [x1, y1, x2, y2]}.'
        )
        rg_res["RG_target_first"].append(
            run_eval("refer_grounding", "RG_target_first", i, [t_img, ref_img], 0, p_tgt_first, gt)
        )
        # Blind salience shortcut control: wrong reference image
        rg_res["RG_wrong_ref"].append(
            run_eval("refer_grounding", "RG_wrong_ref", i, [wrong_ref_img, t_img], 1, p_ref_first, gt)
        )
        # TL-VAM on RG_orig
        rg_res["RG_target_locked_decode"].append(
            run_eval("refer_grounding", "RG_target_locked_decode", i, [ref_img, t_img], 1, p_ref_first, gt, use_tl_vam=True)
        )
        # Two-pass Semantic-Bridge Isolation
        desc = runner.generate_standard(
            [ref_img],
            "Describe the main object in this image concisely in 3 to 10 words (category, color, key visual attributes).",
            max_new_tokens=24,
        )
        rg_res["RG_semantic_bridge"].append(
            run_eval(
                "refer_grounding", "RG_semantic_bridge", i, [t_img], 0,
                f'Locate "{desc}" in this image. Output ONLY JSON: {{"bbox_2d": [x1, y1, x2, y2]}}.',
                gt, extra={"bridge_desc": desc},
            )
        )
        if (i + 1) % 12 == 0:
            print(f"  refer_grounding {i+1}/{len(rg_list)} done ({time.time()-t0:.0f}s)", flush=True)

    summary["tasks"]["refer_grounding"] = {k: summarize_metrics(v) for k, v in rg_res.items()}
    (OUT_DIR / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("refer_grounding summary:", json.dumps(summary["tasks"]["refer_grounding"], indent=2), flush=True)

    # ============================================================
    # TASK 4: multi_view (n=40)
    # ============================================================
    print("\n=== Running Task 4: multi_view (n=40) ===", flush=True)
    mv_res = collections.defaultdict(list)
    mv_pulls = []
    for i, s in enumerate(samples["multi_view"]):
        ref_img = load_resized_image(resolve_image_path(s["ref_image"]))
        ref_mir = ImageOps.mirror(ref_img)
        t_img = load_resized_image(resolve_image_path(s["target_image"]))
        gt = s["gt_box"]

        p_mv_first = (
            "Image 1 and Image 2 show two views of the same scene. "
            "Locate the exact object marked with the red bounding box in Image 1 inside Image 2. "
            'Output ONLY JSON: {"bbox_2d": [x1, y1, x2, y2]}.'
        )
        r_orig = run_eval("multi_view", "MV_orig", i, [ref_img, t_img], 1, p_mv_first, gt, extra={"ref_box": s["ref_box"]})
        mv_res["MV_orig"].append(r_orig)

        r_mir = run_eval("multi_view", "MV_mirror_view1", i, [ref_mir, t_img], 1, p_mv_first, gt, extra={"ref_box": s["ref_box"]})
        mv_res["MV_mirror_view1"].append(r_mir)

        if s["ref_box"] is not None and r_orig["pred_box"] is not None and r_mir["pred_box"] is not None:
            ref_xc = 0.5 * (s["ref_box"][0] + s["ref_box"][2])
            if abs(ref_xc - 0.5) >= 0.08:
                dx_pred = 0.5 * (r_mir["pred_box"][0] + r_mir["pred_box"][2]) - 0.5 * (r_orig["pred_box"][0] + r_orig["pred_box"][2])
                dx_ref = (1.0 - ref_xc) - ref_xc
                mv_pulls.append({"dx_pred": dx_pred, "dx_ref": dx_ref, "signed_pull": dx_pred * (1.0 if dx_ref > 0 else -1.0)})

        p_mv_tgt_first = (
            "Image 1 and Image 2 show two views of the same scene. "
            "Locate the exact object marked with the red bounding box in Image 2 inside Image 1. "
            'Output ONLY JSON: {"bbox_2d": [x1, y1, x2, y2]}.'
        )
        mv_res["MV_target_first"].append(
            run_eval("multi_view", "MV_target_first", i, [t_img, ref_img], 0, p_mv_tgt_first, gt)
        )
        mv_res["MV_target_locked_decode"].append(
            run_eval("multi_view", "MV_target_locked_decode", i, [ref_img, t_img], 1, p_mv_first, gt, use_tl_vam=True)
        )
        desc = runner.generate_standard(
            [ref_img],
            "Describe the exact object marked with the red bounding box in 4 to 12 words (category, color, appearance).",
            max_new_tokens=28,
        )
        mv_res["MV_semantic_bridge"].append(
            run_eval(
                "multi_view", "MV_semantic_bridge", i, [t_img], 0,
                f'Locate "{desc}" in this image. Output ONLY JSON: {{"bbox_2d": [x1, y1, x2, y2]}}.',
                gt, extra={"bridge_desc": desc},
            )
        )
        if (i + 1) % 10 == 0:
            print(f"  multi_view {i+1}/{len(samples['multi_view'])} done ({time.time()-t0:.0f}s)", flush=True)

    mv_summary = {k: summarize_metrics(v) for k, v in mv_res.items()}
    if mv_pulls:
        pulls_arr = np.array([x["signed_pull"] for x in mv_pulls])
        dx_p = np.array([x["dx_pred"] for x in mv_pulls])
        dx_r = np.array([x["dx_ref"] for x in mv_pulls])
        corr = float(np.corrcoef(dx_p, dx_r)[0, 1]) if np.std(dx_p) > 1e-8 else 0.0
        mv_summary["mirror_geometry_stats"] = {
            "n_offcenter_valid": len(mv_pulls),
            "mean_signed_pull": float(np.mean(pulls_arr)),
            "mean_abs_shift": float(np.mean(np.abs(dx_p))),
            "frac_positive_pull": float(np.mean(pulls_arr > 0.005)),
            "pearson_r": corr,
        }
    summary["tasks"]["multi_view"] = mv_summary
    summary["total_seconds"] = round(time.time() - t0, 2)

    (OUT_DIR / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (OUT_DIR / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for r in all_preds:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\n=== ALL PILOT EXPERIMENTS COMPLETED ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
