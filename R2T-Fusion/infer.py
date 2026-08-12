#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run R2T-Fusion inference and compute six image-fusion metrics.

The script discovers every ``<image_id>_<text_index>.txt`` case, saves raw
grayscale and colorized fusion outputs, and reports EN/SF/AG/SD/VIF/CC.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
from third_party import clip
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

import utils
from models.r2t_fusion_trm import R2TFusionNet_t

def save_fused_gray_image(fused_tensor, save_path):
    """
    保存原始融合输出为灰度 PNG。
    这里保存的是模型直接输出的 fused，而不是彩色可视化图。

    参数:
        fused_tensor: torch.Tensor
            形状可为 [1,1,H,W] / [1,H,W] / [H,W]
        save_path: str
            输出 png 路径
    """
    import os
    import cv2
    import numpy as np
    import torch

    x = fused_tensor.detach().float().cpu()

    if x.ndim == 4:   # [B,C,H,W]
        x = x[0]
    if x.ndim == 3:   # [C,H,W]
        x = x[0]

    x = np.asarray(x, dtype=np.float32)

    # 归一化到 [0,255]
    x = x - x.min()
    if x.max() > 1e-8:
        x = x / x.max()
    x_u8 = np.clip(x * 255.0, 0, 255).astype(np.uint8)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cv2.imwrite(save_path, x_u8)
# -----------------------------
# 与训练脚本保持一致的 TextRegionNet
# -----------------------------
class TextRegionNet(nn.Module):
    def __init__(self, in_ch: int = 4, text_dim: int = 512, hidden: int = 32):
        super().__init__()

        self.conv1 = nn.Conv2d(in_ch, hidden, 3, padding=1)
        self.conv2 = nn.Conv2d(hidden, hidden, 3, padding=1)
        self.conv_out = nn.Conv2d(hidden, 1, 1)

        self.text_proj = nn.Linear(text_dim, hidden * 2)
        self.text_to_spatial = nn.Sequential(
            nn.Linear(text_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
        )
        self.spatial_gate = nn.Conv2d(hidden, 1, kernel_size=1)

    def forward(self, vis: torch.Tensor, ir: torch.Tensor, text_feat: torch.Tensor) -> torch.Tensor:
        x = torch.cat([vis, ir], dim=1)  # [B,4,H,W]
        x = F.relu(self.conv1(x))

        t = self.text_proj(text_feat)
        gamma, beta = t.chunk(2, dim=1)
        gamma = gamma.view(-1, gamma.shape[1], 1, 1)
        beta = beta.view(-1, beta.shape[1], 1, 1)
        x = x + 0.5 * (gamma * x + beta)

        t_sp = self.text_to_spatial(text_feat).view(-1, x.shape[1], 1, 1)
        x_sp = x * t_sp
        gate = torch.sigmoid(self.spatial_gate(x_sp))
        x = x * (1.0 + gate)

        x = F.relu(self.conv2(x))
        mask_logit = self.conv_out(x)
        return mask_logit


# -----------------------------
# checkpoint 加载
# -----------------------------
def load_state_flexible(model: nn.Module, state_dict: Dict[str, torch.Tensor], name: str = "model") -> nn.Module:
    model_state = model.state_dict()
    filtered = {}
    skipped = []
    for k, v in state_dict.items():
        if k in model_state and tuple(v.shape) == tuple(model_state[k].shape):
            filtered[k] = v
        else:
            skipped.append(k)
    msg = model.load_state_dict(filtered, strict=False)
    print(f"[{name}] loaded={len(filtered)} skipped={len(skipped)} missing={len(msg.missing_keys)} unexpected={len(msg.unexpected_keys)}")
    if skipped:
        print(f"[{name}] first skipped keys: {skipped[:5]}")
    return model


def load_joint_checkpoint(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    model = R2TFusionNet_t().to(device)
    model.return_attn = False
    model.eval()

    region_net = TextRegionNet().to(device)
    region_net.eval()

    if isinstance(ckpt, dict) and "model" in ckpt:
        load_state_flexible(model, ckpt["model"], name="fusion_model")
    else:
        load_state_flexible(model, ckpt, name="fusion_model")

    if isinstance(ckpt, dict) and "text_region_net" in ckpt:
        load_state_flexible(region_net, ckpt["text_region_net"], name="text_region_net")
    else:
        raise KeyError(f"checkpoint 中没有 text_region_net: {ckpt_path}")

    return model, region_net, ckpt


# -----------------------------
# 数据样本枚举
# -----------------------------
def discover_cases(data_root: Path) -> List[Tuple[str, int]]:
    """
    从 data_root/text 下发现样本。
    兼容两种命名：
    1) IVT:        171_1.txt
    2) RoadScene:  FLIR_05102_1.txt

    解析规则：
    - 最后一个下划线后面的数字视为 text_idx
    - 前面的全部内容视为 image_id
    """
    text_dir = os.path.join(data_root, "text")
    ir_dir = os.path.join(data_root, "ir")
    vis_dir = os.path.join(data_root, "vis")

    if not os.path.isdir(text_dir):
        raise RuntimeError(f"text 目录不存在: {text_dir}")
    if not os.path.isdir(ir_dir):
        raise RuntimeError(f"ir 目录不存在: {ir_dir}")
    if not os.path.isdir(vis_dir):
        raise RuntimeError(f"vis 目录不存在: {vis_dir}")

    txt_files = sorted([
        f for f in os.listdir(text_dir)
        if f.lower().endswith(".txt")
    ])

    cases = []

    for fname in txt_files:
        stem = os.path.splitext(fname)[0]   # 例如: FLIR_05102_1

        # 必须至少有一个下划线，最后一段必须是数字 text_idx
        if "_" not in stem:
            continue

        image_id, text_idx_str = stem.rsplit("_", 1)

        if not text_idx_str.isdigit():
            continue

        text_idx = int(text_idx_str)

        text_path = os.path.join(text_dir, fname)

        # 按常见图像后缀去找对应的 ir / vis 文件
        ir_path = None
        vis_path = None

        for ext in [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]:
            candidate_ir = os.path.join(ir_dir, image_id + ext)
            candidate_vis = os.path.join(vis_dir, image_id + ext)

            if ir_path is None and os.path.exists(candidate_ir):
                ir_path = candidate_ir
            if vis_path is None and os.path.exists(candidate_vis):
                vis_path = candidate_vis

        # 两个模态都找到才算有效样本
        if ir_path is None or vis_path is None:
            print(f"[WARN] skip {fname}: missing ir/vis image for image_id={image_id}")
            continue

        cases.append({
            "image_id": image_id,
            "text_idx": text_idx,
            "text_path": text_path,
            "ir_path": ir_path,
            "vis_path": vis_path,
        })

    if len(cases) == 0:
        raise RuntimeError(
            f"在 {text_dir} 下没有找到合法文本文件。"
            f"当前支持形如 171_1.txt 或 FLIR_05102_1.txt 的命名。"
        )

    print(f"[discover_cases] found {len(cases)} cases from {text_dir}")
    return cases


def filter_cases(cases, image_ids, text_indices):
    """
    兼容两种 case 格式：
    1) 旧格式: tuple/list，例如 (image_id, text_idx, ...)
    2) 新格式: dict，例如 {"image_id": ..., "text_idx": ...}
    """

    def get_image_id(case):
        if isinstance(case, dict):
            return case["image_id"]
        return case[0]

    def get_text_idx(case):
        if isinstance(case, dict):
            return case["text_idx"]
        return case[1]

    if image_ids is not None and len(image_ids) > 0:
        image_set = set(image_ids)
        cases = [c for c in cases if get_image_id(c) in image_set]

    if text_indices is not None and len(text_indices) > 0:
        text_set = set(int(x) for x in text_indices)
        cases = [c for c in cases if int(get_text_idx(c)) in text_set]

    return cases


# -----------------------------
# 数据读取
# -----------------------------
def load_sample(data_root: Path, image_id: str, text_idx: int, device: torch.device):
    ir_path = data_root / "ir" / f"{image_id}.png"
    vis_path = data_root / "vis" / f"{image_id}.png"
    text_path = data_root / "text" / f"{image_id}_{text_idx}.txt"

    ir_dir = os.path.join(data_root, "ir")
    vis_dir = os.path.join(data_root, "vis")
    text_dir = os.path.join(data_root, "text")

    def find_image_path(folder, stem):
        # 依次尝试常见扩展名，优先 jpg/jpeg，再 png
        for ext in [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]:
            p = os.path.join(folder, stem + ext)
            if os.path.exists(p):
                return p
        return None

    ir_path = find_image_path(ir_dir, image_id)
    vis_path = find_image_path(vis_dir, image_id)

    if ir_path is None:
        raise FileNotFoundError(f"IR 图不存在（已尝试 jpg/jpeg/png/bmp/tif/tiff）: {os.path.join(ir_dir, image_id)}.*")
    if vis_path is None:
        raise FileNotFoundError(f"VIS 图不存在（已尝试 jpg/jpeg/png/bmp/tif/tiff）: {os.path.join(vis_dir, image_id)}.*")

    text_path = os.path.join(text_dir, f"{image_id}_{text_idx}.txt")
    if not os.path.exists(text_path):
        raise FileNotFoundError(f"文本不存在: {text_path}")

    with open(text_path, "r", encoding="utf-8") as f:
        description = f.readline().strip()

    image_ir = utils.get_single_train_image(ir_path, mode='L').to(device)
    image_vi = utils.get_single_train_image(vis_path, mode='RGB').to(device)

    # 和原来的推理保持一致：统一先缩放到 0.5
    image_ir = F.interpolate(image_ir, scale_factor=0.5, mode='bilinear', align_corners=False)
    image_vi = F.interpolate(image_vi, scale_factor=0.5, mode='bilinear', align_corners=False)

    # ==========================================================
    # RoadScene 兼容：确保 IR / VIS 的空间尺寸一致
    # 常见情况：VIS 读进来后高宽和 IR 正好互换，例如 (543,174) vs (174,543)
    # 先尝试旋转 VIS 90°；若仍不一致，则强制 resize 到 IR 尺寸
    # ==========================================================
    ir_hw = image_ir.shape[-2:]   # (H, W)
    vi_hw = image_vi.shape[-2:]   # (H, W)

    # 先处理“高宽正好反了”的情况
    if vi_hw == (ir_hw[1], ir_hw[0]):
        image_vi = torch.rot90(image_vi, k=1, dims=(-2, -1))
        vi_hw = image_vi.shape[-2:]
        print(f"[Align] rotate VIS 90° for {image_id}: IR={ir_hw}, VIS(after)={vi_hw}")

    # 如果旋转后仍不一致，就直接把 VIS resize 到 IR 的尺寸
    if vi_hw != ir_hw:
        image_vi = F.interpolate(image_vi, size=ir_hw, mode='bilinear', align_corners=False)
        vi_hw = image_vi.shape[-2:]
        print(f"[Align] resize VIS for {image_id}: IR={ir_hw}, VIS(after)={vi_hw}")

    return image_ir, image_vi, description, ir_path, vis_path


# -----------------------------
# 推理与保存
# -----------------------------
def colorize_fused_with_vis(fused: torch.Tensor, vis_3ch: torch.Tensor) -> torch.Tensor:
    if vis_3ch.shape[1] != 3:
        if fused.shape[1] == 1:
            return fused.repeat(1, 3, 1, 1)
        return fused

    device = fused.device
    fused_np = fused[0].detach().cpu().float().clamp(0, 1).numpy().transpose(1, 2, 0)
    vis_np = vis_3ch[0].detach().cpu().float().clamp(0, 1).numpy().transpose(1, 2, 0)

    hsv = mcolors.rgb_to_hsv(vis_np)

    if fused_np.shape[2] == 1:
        true_luminance = fused_np[..., 0]
    else:
        true_luminance = (
            0.2989 * fused_np[..., 0]
            + 0.5870 * fused_np[..., 1]
            + 0.1140 * fused_np[..., 2]
        )

    vis_luminance = (
        0.2989 * vis_np[..., 0]
        + 0.5870 * vis_np[..., 1]
        + 0.1140 * vis_np[..., 2]
    )

    hsv[..., 2] = true_luminance
    bright_ratio = true_luminance / (vis_luminance + 1e-2)
    s_scale = np.clip(1.5 / (bright_ratio + 0.5), 0.4, 1.0)
    hsv[..., 1] = hsv[..., 1] * s_scale

    color_rgb = mcolors.hsv_to_rgb(hsv)
    color_tensor = torch.from_numpy(color_rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    return color_tensor.clamp(0, 1)


def tensor_to_u8_rgb(x: torch.Tensor) -> np.ndarray:
    x = x.detach().cpu().float().clamp(0, 1)
    if x.shape[1] == 1:
        g = x[0, 0].numpy()
        rgb = np.stack([g, g, g], axis=2)
    else:
        rgb = x[0].numpy().transpose(1, 2, 0)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


@torch.no_grad()
def infer_one_case(
    model: nn.Module,
    region_net: nn.Module,
    clip_model,
    image_ir: torch.Tensor,
    image_vi: torch.Tensor,
    description: str,
    device: torch.device,
    mask_mode: str = "postproc",
):
    text_tokens = clip.tokenize([description]).to(device)
    text_features = clip_model.encode_text(text_tokens).float()
    text_features = F.normalize(text_features, dim=-1)

    pred_mask_logit = region_net(image_vi, image_ir, text_features)
    pred_mask_prob = torch.sigmoid(pred_mask_logit)

    if mask_mode == "prob":
        mask_for_model = pred_mask_prob
    elif mask_mode == "postproc":
        mask_for_model = pred_mask_prob.clamp(0.0, 1.0)
        mask_for_model = mask_for_model.pow(2.0)
        mask_for_model = torch.where(mask_for_model > 0.10, mask_for_model, torch.zeros_like(mask_for_model))
    else:
        raise ValueError(f"未知 mask_mode: {mask_mode}")

    fused, attn_vis, attn_ir, w, logit = model(
        vis=image_vi,
        ir=image_ir,
        text_features=text_features,
        text_masks=mask_for_model,
    )

    fused_color = colorize_fused_with_vis(fused, image_vi)
    return pred_mask_prob, mask_for_model, fused, fused_color


def save_image_rgb(path: Path, rgb_u8: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
    ok = cv2.imwrite(str(path), bgr)
    if not ok:
        raise RuntimeError(f"保存图片失败: {path}")


# -----------------------------
# 指标实现（SPGFusion 风格）
# -----------------------------
def rgb_to_y(img_rgb: np.ndarray) -> np.ndarray:
    img = img_rgb.astype(np.float32)
    y = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    return y.astype(np.float32)


def ensure_same_size(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = a.shape[:2]
    if b.shape[:2] != (h, w):
        b = cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR)
    if c.shape[:2] != (h, w):
        c = cv2.resize(c, (w, h), interpolation=cv2.INTER_LINEAR)
    return a, b, c


def metric_entropy(img_y: np.ndarray) -> float:
    img_u8 = np.clip(np.round(img_y), 0, 255).astype(np.uint8)
    hist = cv2.calcHist([img_u8], [0], None, [256], [0, 256]).ravel()
    prob = hist / (hist.sum() + 1e-12)
    prob = prob[prob > 0]
    return float(-(prob * np.log2(prob)).sum())


def metric_std(img_y: np.ndarray) -> float:
    return float(np.std(img_y, dtype=np.float64))


def metric_ag(img_y: np.ndarray) -> float:
    gx = img_y[:, 1:] - img_y[:, :-1]
    gy = img_y[1:, :] - img_y[:-1, :]
    gx = gx[:-1, :]
    gy = gy[:, :-1]
    grad = np.sqrt((gx * gx + gy * gy) / 2.0)
    return float(np.mean(grad, dtype=np.float64))


def metric_sf(img_y: np.ndarray) -> float:
    rf = np.sqrt(np.mean((img_y[1:, :] - img_y[:-1, :]) ** 2, dtype=np.float64))
    cf = np.sqrt(np.mean((img_y[:, 1:] - img_y[:, :-1]) ** 2, dtype=np.float64))
    return float(np.sqrt(rf * rf + cf * cf))


def metric_cc(fused_y: np.ndarray, vis_y: np.ndarray, ir_y: np.ndarray) -> float:
    def _corr(a: np.ndarray, b: np.ndarray) -> float:
        a = a.astype(np.float64).ravel()
        b = b.astype(np.float64).ravel()
        a_mean = a.mean()
        b_mean = b.mean()
        num = np.sum((a - a_mean) * (b - b_mean))
        den = np.sqrt(np.sum((a - a_mean) ** 2) * np.sum((b - b_mean) ** 2)) + 1e-12
        return float(num / den)

    cc_vis = _corr(fused_y, vis_y)
    cc_ir = _corr(fused_y, ir_y)
    return float((cc_vis + cc_ir) / 2.0)


def vifp_mscale(ref: np.ndarray, dist: np.ndarray, sigma_nsq: float = 2.0) -> float:
    ref = ref.astype(np.float32)
    dist = dist.astype(np.float32)

    eps = 1e-10
    num = 0.0
    den = 0.0

    for scale in range(1, 5):
        N = 2 ** (4 - scale + 1) + 1
        sd = N / 5.0

        if scale > 1:
            ref = cv2.GaussianBlur(ref, (N, N), sd)[::2, ::2]
            dist = cv2.GaussianBlur(dist, (N, N), sd)[::2, ::2]

        mu1 = cv2.GaussianBlur(ref, (N, N), sd)
        mu2 = cv2.GaussianBlur(dist, (N, N), sd)

        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = cv2.GaussianBlur(ref * ref, (N, N), sd) - mu1_sq
        sigma2_sq = cv2.GaussianBlur(dist * dist, (N, N), sd) - mu2_sq
        sigma12 = cv2.GaussianBlur(ref * dist, (N, N), sd) - mu1_mu2

        sigma1_sq = np.maximum(0.0, sigma1_sq)
        sigma2_sq = np.maximum(0.0, sigma2_sq)

        g = sigma12 / (sigma1_sq + eps)
        sv_sq = sigma2_sq - g * sigma12

        g[sigma1_sq < eps] = 0.0
        sv_sq[sigma1_sq < eps] = sigma2_sq[sigma1_sq < eps]
        sigma1_sq[sigma1_sq < eps] = 0.0

        g[sigma2_sq < eps] = 0.0
        sv_sq[sigma2_sq < eps] = 0.0

        sv_sq[g < 0] = sigma2_sq[g < 0]
        g[g < 0] = 0.0
        sv_sq = np.maximum(eps, sv_sq)

        num += np.sum(np.log10(1.0 + (g * g) * sigma1_sq / (sv_sq + sigma_nsq)))
        den += np.sum(np.log10(1.0 + sigma1_sq / sigma_nsq))

    if den <= eps:
        return 1.0
    return float(num / den)


def metric_vif_fusion(fused_y: np.ndarray, vis_y: np.ndarray, ir_y: np.ndarray) -> float:
    return float(vifp_mscale(vis_y, fused_y) + vifp_mscale(ir_y, fused_y))


# -----------------------------
# CDF 绘图
# -----------------------------
def plot_cdf_curves(df: pd.DataFrame, save_path: Path) -> None:
    metrics = ["EN", "SF", "AG", "SD", "VIF", "CC"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    for ax, metric in zip(axes, metrics):
        values = np.sort(df[metric].dropna().to_numpy(dtype=np.float64))
        if len(values) == 0:
            ax.set_title(metric)
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            continue
        x = np.arange(1, len(values) + 1, dtype=np.float64) / len(values)
        ax.plot(x, values, linewidth=1.8)
        ax.set_title(metric)
        ax.set_xlabel("Cumulative distribution")
        ax.set_ylabel(metric)
        ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# -----------------------------
# 主函数
# -----------------------------
def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run R2T-Fusion on a validation split or the official 250-pair "
            "IVT-LLVIP test set."
        )
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        required=True,
        help="Joint checkpoint path.",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        required=True,
        help="Validation root or official 250-pair IVT-LLVIP test root.",
    )
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--mask_mode", type=str, default="postproc", choices=["prob", "postproc"])
    parser.add_argument("--image_ids", nargs="*", default=None, help="可选：固定 image_id 子集，例如 171 239 706")
    parser.add_argument("--text_indices", nargs="*", type=int, default=None, help="可选：固定 text_idx 子集，例如 1 2 3")
    parser.add_argument("--save_mask", action="store_true", help="额外保存 pred_mask 图")
    parser.add_argument("--print_every", type=int, default=50, help="终端每多少个样本打印一次进度，默认 50")
    parser.add_argument("--save_vis_panel", action="store_true", help="额外保存 2x2 可视化图")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)

    fused_dir = out_dir / "fused"               # 彩色显示版
    fused_gray_dir = out_dir / "fused_gray"     # 原始灰度版（用于公平对比和指标）
    mask_dir = out_dir / "pred_mask"
    panel_dir = out_dir / "panels"

    out_dir.mkdir(parents=True, exist_ok=True)
    fused_dir.mkdir(parents=True, exist_ok=True)
    fused_gray_dir.mkdir(parents=True, exist_ok=True)

    if args.save_mask:
        mask_dir.mkdir(parents=True, exist_ok=True)
    if args.save_vis_panel:
        panel_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")

    print("[Load] CLIP ViT-B/16")
    clip_model, _ = clip.load("ViT-B/16", device=device)
    clip_model.eval()
    for p in clip_model.parameters():
        p.requires_grad = False

    print(f"[Load] checkpoint: {args.ckpt}")
    model, region_net, ckpt = load_joint_checkpoint(args.ckpt, device)

    cases = discover_cases(data_root)
    cases = filter_cases(cases, args.image_ids, args.text_indices)
    if not cases:
        raise RuntimeError("筛选后没有任何样本可跑，请检查 --image_ids / --text_indices")
    print(f"[Cases] total={len(cases)}")

    records: List[Dict[str, object]] = []
    total_cases = len(cases)
    for case_i, case in enumerate(cases, start=1):
        if isinstance(case, dict):
            image_id = case["image_id"]
            text_idx = case["text_idx"]
        else:
            image_id, text_idx = case
        image_ir, image_vi, description, ir_path, vis_path = load_sample(data_root, image_id, text_idx, device)
        pred_mask_prob, mask_for_model, fused, fused_color = infer_one_case(
            model=model,
            region_net=region_net,
            clip_model=clip_model,
            image_ir=image_ir,
            image_vi=image_vi,
            description=description,
            device=device,
            mask_mode=args.mask_mode,
        )

        # ===== 文件名 =====
        fused_name = f"{image_id}_t{text_idx}.png"

        # ===== 1) 保存原始灰度融合图 =====
        fused_gray_path = fused_gray_dir / fused_name
        save_fused_gray_image(fused, str(fused_gray_path))

        # ===== 2) 保存彩色显示版融合图 =====
        fused_rgb_u8 = tensor_to_u8_rgb(fused_color)
        fused_path = fused_dir / fused_name
        save_image_rgb(fused_path, fused_rgb_u8)

        if args.save_mask:
            mask_u8 = np.clip(pred_mask_prob[0, 0].detach().cpu().float().numpy() * 255.0, 0, 255).astype(np.uint8)
            cv2.imwrite(str(mask_dir / fused_name), mask_u8)

        if args.save_vis_panel:
            fig, axes = plt.subplots(2, 2, figsize=(10, 6), dpi=180)
            axes[0, 0].imshow(tensor_to_u8_rgb(image_ir)); axes[0, 0].set_title("IR"); axes[0, 0].axis("off")
            axes[0, 1].imshow(tensor_to_u8_rgb(image_vi)); axes[0, 1].set_title("VIS"); axes[0, 1].axis("off")
            axes[1, 0].imshow(pred_mask_prob[0, 0].detach().cpu().float().numpy(), cmap='gray', vmin=0, vmax=1)
            axes[1, 0].set_title(f"Pred Mask\nmean={pred_mask_prob.mean().item():.4f}")
            axes[1, 0].axis("off")
            axes[1, 1].imshow(fused_rgb_u8); axes[1, 1].set_title("Fusion"); axes[1, 1].axis("off")
            fig.suptitle(f"id={image_id} | textIndex={text_idx}\n{description}", fontsize=12, y=0.98)
            plt.tight_layout(rect=[0, 0, 1, 0.95])
            fig.savefig(panel_dir / fused_name)
            plt.close(fig)

        vis_rgb = cv2.cvtColor(cv2.imread(str(vis_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        ir_img = cv2.imread(str(ir_path), cv2.IMREAD_UNCHANGED)
        if ir_img is None:
            raise FileNotFoundError(f"读取 IR 失败: {ir_path}")
        if ir_img.ndim == 2:
            ir_rgb = cv2.cvtColor(ir_img, cv2.COLOR_GRAY2RGB)
        elif ir_img.ndim == 3 and ir_img.shape[2] == 3:
            ir_rgb = cv2.cvtColor(ir_img, cv2.COLOR_BGR2RGB)
        elif ir_img.ndim == 3 and ir_img.shape[2] == 4:
            ir_rgb = cv2.cvtColor(ir_img, cv2.COLOR_BGRA2RGB)
        else:
            raise ValueError(f"不支持的 IR 形状: {ir_img.shape}")

        # ===== 用原始 fused 计算灰度指标，而不是用彩色显示图 =====
        fused_gray = fused.detach().cpu().float()
        if fused_gray.ndim == 4:   # [B,C,H,W]
            fused_gray = fused_gray[0]
        if fused_gray.ndim == 3:   # [C,H,W]
            fused_gray = fused_gray[0]
        fused_gray = np.asarray(fused_gray, dtype=np.float32)

        # 与 save_fused_gray_image 保持一致：归一化到 [0,255]
        fused_gray = fused_gray - fused_gray.min()
        if fused_gray.max() > 1e-8:
            fused_gray = fused_gray / fused_gray.max()
        fused_gray_u8 = np.clip(fused_gray * 255.0, 0, 255).astype(np.uint8)

        # vis / ir 仍然读原图
        fused_gray_rgb, vis_rgb, ir_rgb = ensure_same_size(
            cv2.cvtColor(fused_gray_u8, cv2.COLOR_GRAY2RGB),
            vis_rgb,
            ir_rgb
        )

        fused_y = fused_gray_rgb[..., 0].astype(np.float32)
        vis_y = rgb_to_y(vis_rgb)
        ir_y = rgb_to_y(ir_rgb)

        record = {
            "image_id": image_id,
            "text_idx": text_idx,
            "text": description,
            "ckpt": os.path.basename(args.ckpt),
            "EN": metric_entropy(fused_y),
            "SF": metric_sf(fused_y),
            "AG": metric_ag(fused_y),
            "SD": metric_std(fused_y),
            "VIF": metric_vif_fusion(fused_y, vis_y, ir_y),
            "CC": metric_cc(fused_y, vis_y, ir_y),
            "pred_mask_mean": float(pred_mask_prob.mean().item()),
            "pred_mask_max": float(pred_mask_prob.max().item()),
            "mask_for_model_mean": float(mask_for_model.mean().item()),
            "fusion_mean": float(fused.mean().item()),
            "fused_gray_path": str(fused_gray_path),
            "fused_path": str(fused_path),
            "vis_path": str(vis_path),
            "ir_path": str(ir_path),
        }
        records.append(record)

        if args.print_every > 0 and (case_i % args.print_every == 0 or case_i == total_cases):
            print(
                f"[Progress] {case_i}/{total_cases} "
                f"image={image_id} text_idx={text_idx} "
                f"EN={record['EN']:.4f} SF={record['SF']:.4f} AG={record['AG']:.4f} "
                f"SD={record['SD']:.4f} VIF={record['VIF']:.4f} CC={record['CC']:.4f} "
                f"mask_mean={record['pred_mask_mean']:.4f}"
            )

    per_case_df = pd.DataFrame(records)
    per_case_cols = [
        "image_id", "text_idx", "text", "ckpt",
        "EN", "SF", "AG", "SD", "VIF", "CC",
        "pred_mask_mean", "pred_mask_max", "mask_for_model_mean", "fusion_mean",
        "fused_gray_path", "fused_path", "vis_path", "ir_path",
    ]
    per_case_df = per_case_df[per_case_cols]
    per_case_path = out_dir / "per_case_metrics.csv"
    per_case_df.to_csv(per_case_path, index=False, encoding="utf-8-sig")

    summary_rows = []
    for metric in ["EN", "SF", "AG", "SD", "VIF", "CC"]:
        vals = per_case_df[metric].dropna().to_numpy(dtype=np.float64)
        summary_rows.append({
            "metric": metric,
            "mean": float(vals.mean()) if len(vals) else float("nan"),
            "std": float(vals.std(ddof=0)) if len(vals) else float("nan"),
            "count": int(len(vals)),
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_path = out_dir / "summary_metrics.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    cdf_path = out_dir / "cdf_curves.png"
    plot_cdf_curves(per_case_df, cdf_path)

    print(f"[OK] fused gray images -> {fused_gray_dir}")
    print(f"[OK] fused images      -> {fused_dir}")
    if args.save_mask:
        print(f"[OK] pred masks       -> {mask_dir}")
    if args.save_vis_panel:
        print(f"[OK] vis panels       -> {panel_dir}")
    print(f"[OK] per-case metrics -> {per_case_path}")
    print(f"[OK] summary metrics  -> {summary_path}")
    print(f"[OK] cdf curves       -> {cdf_path}")
    print("\nSummary:")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
