"""Train R2T-Fusion, a text-guided controllable fusion model.

R2T-Fusion extends the public TextFusion code with a Restormer-style
backbone, a text-conditioned spatial response predictor, and configurable
ground-truth-to-predicted-mask annealing. See NOTICE.md for upstream credits.
"""

import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:64'
import argparse
import json
import sys
import time
import math
from pathlib import Path
from utils import gradient, gradient2
import numpy as np
from tqdm import tqdm, trange
import random
import torch
from torch.optim import AdamW
import textwrap
import matplotlib.pyplot as plt
import utils
from models.r2t_fusion import R2TFusionNet_t
from args_fusion import args
from mask_annealing import SCHEDULES, canonical_schedule_name, mask_mix_ratio, schedule_values
import torch.nn.functional as F
from third_party import clip
import re
from PIL import Image
from torch.optim.lr_scheduler import CosineAnnealingLR
import inspect
import matplotlib
import torch.nn as nn
import matplotlib.colors as mcolors
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Noto Sans CJK SC', 'Arial Unicode MS', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False


# ===================== 动态路由模块 =====================
class TextRegionNet(nn.Module):
    def __init__(self, in_ch=4, text_dim=512, hidden=32):
        super().__init__()

        self.conv1 = nn.Conv2d(in_ch, hidden, 3, padding=1)
        self.conv2 = nn.Conv2d(hidden, hidden, 3, padding=1)
        self.conv_out = nn.Conv2d(hidden, 1, 1)

        # 全局 FiLM：保留你原来的通道调制
        self.text_proj = nn.Linear(text_dim, hidden * 2)

        # ===== 新增：文本条件空间门控 =====
        self.text_to_spatial = nn.Sequential(
            nn.Linear(text_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden)
        )
        self.spatial_gate = nn.Conv2d(hidden, 1, kernel_size=1)

    def forward(self, vis, ir, text_feat):
        # vis: [B,3,H,W], ir: [B,1,H,W], text_feat: [B,512]
        x = torch.cat([vis, ir], dim=1)  # [B,4,H,W]

        # ===== 第1层卷积 =====
        x = F.relu(self.conv1(x))

        # ===== 原有：全局文本 FiLM =====
        t = self.text_proj(text_feat)
        gamma, beta = t.chunk(2, dim=1)
        gamma = gamma.view(-1, gamma.shape[1], 1, 1)
        beta  = beta.view(-1, beta.shape[1], 1, 1)

        x = x + 0.5 * (gamma * x + beta)

        # ===== 新增：文本条件空间门控 =====
        # 目的：不再只做“全局偏置”，而是让文本对不同空间位置产生不同影响
        t_sp = self.text_to_spatial(text_feat).view(-1, x.shape[1], 1, 1)   # [B,hidden,1,1]
        x_sp = x * t_sp
        gate = torch.sigmoid(self.spatial_gate(x_sp))                        # [B,1,H,W]

        # 用 gate 对特征图做空间增强
        x = x * (1.0 + gate)

        # ===== 第2层卷积 =====
        x = F.relu(self.conv2(x))

        # 输出 raw logits，训练时配合 BCEWithLogitsLoss / binary_cross_entropy_with_logits
        mask_logit = self.conv_out(x)
        return mask_logit
# ===================== 工具函数 =====================
def set_seed(seed=2026):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def parse_training_args():
    parser = argparse.ArgumentParser(
        description="Train R2T-Fusion with a configurable GT-to-predicted-mask schedule."
    )
    parser.add_argument("--mask-schedule", default="discrete-4", choices=SCHEDULES)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help=(
            "R2T-Fusion training split root containing ir/, vis/, text/, and "
            "association/. The paper split has 1600 image pairs (8000 image-text "
            "samples), grouped by image pair with seed 2026."
        ),
    )
    parser.add_argument("--output-root", type=Path, default=Path("runs"))
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Exact run directory. Defaults to OUTPUT_ROOT/SCHEDULE/seed_SEED.",
    )
    parser.add_argument("--epochs", type=int, default=args.epochs)
    parser.add_argument(
        "--train-number",
        type=int,
        default=args.trainNumber,
        help="Number of training image pairs; paper protocol default: 1600.",
    )
    parser.add_argument("--device", type=int, default=args.device)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--input-scale",
        type=float,
        default=0.5,
        help="Spatial scale applied to IVT images and masks. Keep 0.5 for the formal ablation.",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Use automatic mixed precision to reduce training memory.",
    )
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="Load model weights only and reset epoch, optimizer, scheduler and scaler.",
    )
    parser.add_argument(
        "--resume-checkpoint",
        type=Path,
        default=None,
        help="Resume the complete training state. Do not use this as shared initialization.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional global-step limit for pilot runs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write and print the resolved configuration without loading models.",
    )
    parsed = parser.parse_args()
    if parsed.init_checkpoint is not None and parsed.resume_checkpoint is not None:
        parser.error("--init-checkpoint and --resume-checkpoint are mutually exclusive")
    if parsed.epochs <= 0:
        parser.error("--epochs must be positive")
    if parsed.train_number <= 0:
        parser.error("--train-number must be positive")
    if parsed.max_steps is not None and parsed.max_steps <= 0:
        parser.error("--max-steps must be positive")
    if parsed.input_scale <= 0:
        parser.error("--input-scale must be positive")
    return parsed


def apply_training_args(parsed):
    schedule = canonical_schedule_name(parsed.mask_schedule)
    run_dir = parsed.run_dir or (parsed.output_root / schedule / f"seed_{parsed.seed}")

    args.mask_schedule = schedule
    args.seed = parsed.seed
    args.data_root = str(parsed.data_root)
    args.run_dir = str(run_dir)
    args.save_model_dir = str(run_dir / "models")
    args.save_loss_dir = str(run_dir / "loss")
    args.epochs = parsed.epochs
    args.trainNumber = parsed.train_number
    args.device = parsed.device
    args.cuda = 0 if parsed.cpu else 1
    args.input_scale = parsed.input_scale
    args.use_amp = parsed.amp
    args.init_checkpoint = str(parsed.init_checkpoint) if parsed.init_checkpoint else None
    args.resume_checkpoint = str(parsed.resume_checkpoint) if parsed.resume_checkpoint else None
    args.max_steps = parsed.max_steps
    args.dry_run = parsed.dry_run
    # Disable the ambiguous legacy checkpoint setting.  Experiments must use
    # either init_checkpoint (weights only) or resume_checkpoint (full state).
    args.model_path_gray = None
    return args
def colorize_fused_with_vis(fused, vis_3ch):
    """
    色彩唤醒版：利用红外亮度点亮可见光中的真实色彩，拒绝纯白，拒绝霓虹噪声
    """
    if vis_3ch.shape[1] != 3:
        if fused.shape[1] == 1:
            return fused.repeat(1, 3, 1, 1)
        return fused

    device = fused.device
    fused_np = fused[0].detach().cpu().float().clamp(0, 1).numpy().transpose(1, 2, 0)
    vis_np = vis_3ch[0].detach().cpu().float().clamp(0, 1).numpy().transpose(1, 2, 0)
    # 1. 转到 HSV 空间
    hsv = mcolors.rgb_to_hsv(vis_np)
    
    # 2. 计算亮度
    if fused_np.shape[2] == 1:
        true_luminance = fused_np[..., 0]
    else:
        true_luminance = (
            0.2989 * fused_np[..., 0] +
            0.5870 * fused_np[..., 1] +
            0.1140 * fused_np[..., 2]
        )

    vis_luminance = (
        0.2989 * vis_np[..., 0] +
        0.5870 * vis_np[..., 1] +
        0.1140 * vis_np[..., 2]
    )
    
    # 3. 更新亮度通道 (V)
    hsv[..., 2] = true_luminance
    
    # 4. 🌟 核心改进：饱和度自适应调节 🌟
    # 我们不再强制压到 0，而是计算一个提亮比例
    # ratio 表示红外比可见光亮了多少倍
    bright_ratio = true_luminance / (vis_luminance + 1e-2)
    
    # 【逻辑】：
    # 如果原本就很亮（bright_ratio接近1），保持原色。
    # 如果原本很暗但被红外大幅提亮（bright_ratio很大），
    # 我们适度降低饱和度以滤除电子噪声，但保留 40%~60% 的原始色彩，防止变纯白。
    s_scale = np.clip(1.5 / (bright_ratio + 0.5), 0.4, 1.0) 
    
    hsv[..., 1] = hsv[..., 1] * s_scale
    
    # 5. 转回 RGB
    color_rgb = mcolors.hsv_to_rgb(hsv)
    color_tensor = torch.from_numpy(color_rgb).permute(2,0,1).unsqueeze(0).to(device)
    
    return color_tensor.clamp(0,1)
def save_fusion_canvas_annotated(
    image_ir, image_vi, mask, fused,
    save_path,
    image_id=None,
    epoch=None,
    global_step=None,
    textIndex=None,
    description=None,
    max_desc_chars=220,
    wrap_width=70,
    dpi=160
):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    B, _, H, W = image_ir.shape

    for b in range(B):
        ir = image_ir[b].detach().float().cpu().clamp(0, 1).numpy().squeeze() * 255.0
        ir_rgb = np.stack([ir, ir, ir], axis=2).astype(np.uint8)

        vi_t = image_vi[b].detach().float().cpu().clamp(0, 1)
        if vi_t.shape[0] == 1:
            vi = vi_t[0].numpy() * 255.0
            vi_rgb = np.stack([vi, vi, vi], axis=2).astype(np.uint8)
        else:
            vi_rgb = (vi_t.numpy().transpose(1,2,0) * 255.0).astype(np.uint8)

        m = mask[b].detach().float().cpu().clamp(0, 1).numpy().squeeze() * 255.0
        m_rgb = np.stack([m, m, m], axis=2).astype(np.uint8)

        fu_t = fused[b].detach().float().cpu().clamp(0,1)
        if fu_t.shape[0] == 3:
            fu_rgb = (fu_t.numpy().transpose(1,2,0) * 255.0).astype(np.uint8)
        else:
            fu = fu_t[0].numpy() * 255.0
            fu_rgb = np.stack([fu, fu, fu], axis=2).astype(np.uint8)

        fig, axes = plt.subplots(2, 2, figsize=(10, 6), dpi=dpi)

        axes[0,0].imshow(ir_rgb); axes[0,0].set_title("IR"); axes[0,0].axis("off")
        axes[0,1].imshow(vi_rgb); axes[0,1].set_title("VIS"); axes[0,1].axis("off")
        axes[1,0].imshow(m_rgb); axes[1,0].set_title("Mask"); axes[1,0].axis("off")
        axes[1,1].imshow(fu_rgb); axes[1,1].set_title("Fusion"); axes[1,1].axis("off")

        header_parts = []
        if image_id: header_parts.append(f"id={image_id}")
        if epoch: header_parts.append(f"epoch={epoch}")
        if global_step: header_parts.append(f"step={global_step}")
        if textIndex: header_parts.append(f"textIndex={textIndex}")
        if header_parts:
            fig.suptitle(" | ".join(header_parts), fontsize=12, y=0.98)

        if description:
            desc = str(description).strip()
            if len(desc) > max_desc_chars:
                desc = desc[:max_desc_chars] + " ..."
            desc_wrapped = "\n".join(textwrap.wrap(desc, width=wrap_width)) if desc else ""
            if desc_wrapped:
                fig.text(0.5, 0.02, desc_wrapped, ha="center", va="bottom", fontsize=10)

        plt.tight_layout(rect=[0, 0.06, 1, 0.95])
        fig.savefig(save_path if B==1 else save_path.replace(".png", f"_b{b}.png"))
        plt.close(fig)

def export_args_dict(args_obj):
    out = {}
    for k, v in vars(args_obj).items():
        if k.startswith("__"):
            continue
        if inspect.isroutine(v) or inspect.isdatadescriptor(v):
            continue
        out[k] = v
    return out


def save_run_config():
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    config = export_args_dict(args)
    config["schedule_values"] = schedule_values(args.mask_schedule, args.epochs)
    config["mask_mix_definition"] = (
        "used_mask=(1-lambda_e)*gt_mask+lambda_e*predicted_mask"
    )
    config_path = run_dir / "run_config.json"
    config_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return config_path

# ===================== 主训练函数 =====================
def main():
    set_seed(args.seed)
    config_path = save_run_config()
    schedule_preview = schedule_values(args.mask_schedule, args.epochs)
    print(
        f"[Experiment] schedule={args.mask_schedule} seed={args.seed} "
        f"epochs={args.epochs} train_number={args.trainNumber}"
    )
    print(f"[Experiment] run_dir={args.run_dir}")
    print(f"[Experiment] config={config_path}")
    print(
        "[Experiment] lambda_e="
        + ", ".join(f"{value:.6f}" for value in schedule_preview)
    )
    if args.dry_run:
        print("[DryRun] Configuration validated; model loading and training were skipped.")
        return

    # 设备设置
    dev = torch.device(f"cuda:{args.device}" if (args.cuda and torch.cuda.is_available()) else "cpu")

    # 1. 加载预训练模型
    clip_model, _ = clip.load("ViT-B/16", device=dev)
    clip_model.eval()
    for p in clip_model.parameters():
        p.requires_grad = False

    # 2. 数据准备
    patchPrePath = os.path.join(args.data_root, "")
    PatchPaths = utils.generateTrainNumberIndex(
        directory=patchPrePath,
        expected_count=args.trainNumber,
    )
    batch_size = args.batch_size
    # ✅ 【新增】：在加载模型前，先算出来一个 Epoch 有多少步 (即 batches)
    _, total_batches = utils.load_datasetPair(PatchPaths, batch_size)

    os.makedirs(args.save_loss_dir, exist_ok=True)
    os.makedirs(args.save_model_dir, exist_ok=True)
    CLIP_MASK_CACHE_DIR = os.path.join(args.save_loss_dir, "clip_union_mask_cache")
    os.makedirs(CLIP_MASK_CACHE_DIR, exist_ok=True)

    # 3. 模型初始化
    r2t_fusion_model = R2TFusionNet_t()
    text_region_net = TextRegionNet().to(dev)
    r2t_fusion_model.return_attn = False
    print(r2t_fusion_model)

    if args.cuda:
        r2t_fusion_model.to(dev)
        
    USE_AMP = bool(args.use_amp and dev.type == "cuda")
    optimizer = AdamW([
        {'params': r2t_fusion_model.parameters(), 'lr': args.lr * 0.25},
        {'params': text_region_net.parameters(), 'lr': args.lr * 0.10}
    ], lr=args.lr * 0.25)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    # A conservative initial scale avoids the first pilot step being skipped on
    # this multi-loss training objective.
    scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP, init_scale=1024.0)

    # 4. 加载 checkpoint（如果有）
    global_step = 0
    start_epoch = 0
    resume_step_in_epoch = 0  # ✅ 【新增】：用来记录当前 Epoch 跑到第几张图了
    checkpoint_path = args.resume_checkpoint or args.init_checkpoint
    resume_training = args.resume_checkpoint is not None
    print(
        f"[Checkpoint] mode={'resume' if resume_training else 'init-only'} "
        f"path={checkpoint_path}"
    )
    if checkpoint_path:
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

        ckpt_state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint

        # ===== 1. 先只恢复模型权重 =====
        try:
            r2t_fusion_model.load_state_dict(ckpt_state, strict=True)
            print("[CKPT] model strict load OK")
        except RuntimeError as e:
            print(f"[CKPT] model strict load failed: {e}")
            filtered_state = {
                k: v for k, v in ckpt_state.items()
                if k in r2t_fusion_model.state_dict()
                and v.shape == r2t_fusion_model.state_dict()[k].shape
            }
            r2t_fusion_model.load_state_dict(filtered_state, strict=False)
            print("[CKPT] model warm-start load OK")

        # ===== 2. 再恢复 text_region_net（如果有）=====
        if isinstance(checkpoint, dict) and "text_region_net" in checkpoint:
            try:
                text_region_net.load_state_dict(checkpoint["text_region_net"], strict=True)
                print("[CKPT] text_region_net load OK")
            except RuntimeError as e:
                print(f"[CKPT] text_region_net load failed: {e}")

        # ===== 3. 先恢复步数，不要因为 optimizer 报错就丢掉 =====
        if resume_training and isinstance(checkpoint, dict):
            global_step = checkpoint.get("global_step", 0)
            start_epoch = global_step // total_batches
            resume_step_in_epoch = global_step % total_batches
            print(f"[CKPT] resume target: epoch={start_epoch}, global_step={global_step}, step_in_epoch={resume_step_in_epoch}")
            #从0开始跑，丢掉步数记录，避免 optimizer 不兼容导致无法加载模型权重
            # global_step = 0
            # start_epoch = 0
            # resume_step_in_epoch = 0
            # print("[CKPT] warm start only: reset optimizer/scheduler/scaler and step counters")

        # ===== 4. optimizer / scheduler / scaler 单独=====
        if resume_training and isinstance(checkpoint, dict) and "optimizer" in checkpoint:
            try:
                optimizer.load_state_dict(checkpoint["optimizer"])
                print("[CKPT] optimizer load OK")
            except Exception as e:
                print(f"[CKPT] optimizer load failed, ignore and continue: {e}")

        if resume_training and isinstance(checkpoint, dict) and "scheduler" in checkpoint:
            try:
                scheduler.load_state_dict(checkpoint["scheduler"])
                print("[CKPT] scheduler load OK")
            except Exception as e:
                print(f"[CKPT] scheduler load failed, ignore and continue: {e}")

        if resume_training and isinstance(checkpoint, dict) and "scaler" in checkpoint and checkpoint["scaler"] is not None:
            try:
                scaler.load_state_dict(checkpoint["scaler"])
                print("[CKPT] scaler load OK")
            except Exception as e:
                print(f"[CKPT] scaler load failed, ignore and continue: {e}")

        if not resume_training:
            print("[CKPT] initialization weights loaded; training state reset to step 0")

    # 损失函数
    mse_loss = torch.nn.MSELoss(reduction="mean")
    l1_loss = torch.nn.L1Loss(reduction="mean")

    # 训练记录
    Record_matrix_total_loss = []
    Record_matrix_content_loss = []
    Record_matrix_decomposition_loss = []

    def ensure_map_1ch(x, out_hw, device, fill=0.0):
        # 输入任何形状的数据（2D/3D/4D、多通道、不同尺寸），都输出标准的 [1,1,H,W] 格式的单通道图。
        H, W = out_hw
        if x is None or not torch.is_tensor(x):
            return torch.full((1,1,H,W), float(fill), device=device, dtype=torch.float32)
        if x.dim() == 4 and x.shape[1] != 1:
            x = x.mean(dim=1, keepdim=True)
        elif x.dim() == 2:
            x = x.unsqueeze(0).unsqueeze(0)
        elif x.dim() == 3:
            x = x.unsqueeze(1)
        if x.shape[-2] != H or x.shape[-1] != W:
            x = F.interpolate(x.float(), size=(H,W), mode="bilinear", align_corners=False)
        return x.to(device=device, dtype=torch.float32)
    
    def safe_item(x):
        if torch.is_tensor(x):
            return x.detach().item()
        return float(x)
    # ===================== 训练循环 =====================
    SAVE_INTERVAL = 200
    SAVE_TEXTINDICES = {1, 2, 3}
    PRINT_EVERY = 20
    DEBUG_VERBOSE_EVERY = 100

    stop_training = False
    for epoch in trange(start_epoch, args.epochs):
        r2t_fusion_model.train()
        text_region_net.train()
        mix_ratio = mask_mix_ratio(args.mask_schedule, epoch)
        print(
            f'Epoch {epoch}..... lr={optimizer.param_groups[0]["lr"]:.6f} '
            f'lambda_e={mix_ratio:.6f} schedule={args.mask_schedule}'
        )

        patchesPaths, batches = utils.load_datasetPair(PatchPaths, batch_size)

        for i in range(batches):
            if args.max_steps is not None and global_step >= args.max_steps:
                stop_training = True
                print(f"[Stop] Reached max_steps={args.max_steps}")
                break

            # ✅ 【核心控制】：如果是接着跑的那个 Epoch，且还没到断点位置，直接跳过！
            if epoch == start_epoch and i < resume_step_in_epoch:
                continue            

            optimizer.zero_grad(set_to_none=True)
            image_paths = patchesPaths[i * batch_size:(i * batch_size + batch_size)]
            image_id = image_paths[0]

            # 加载图像（只一次）
            image_ir = utils.get_single_train_image(patchPrePath + "ir/" + image_id + ".png", mode='L')
            image_vi = utils.get_single_train_image(patchPrePath + "vis/" + image_id + ".png", mode='RGB')
            image_ir = F.interpolate(
                image_ir, scale_factor=args.input_scale,
                mode='bilinear', align_corners=False
            ).to(dev)
            image_vi = F.interpolate(
                image_vi, scale_factor=args.input_scale,
                mode='bilinear', align_corners=False
            ).to(dev)
                    
            fused_cache = []
            w_cache = []
            logit_cache = []
            mask_cache = []

            sum_interestedLoss = torch.tensor(0.0, device=dev)
            sum_nonInterestedLoss = torch.tensor(0.0, device=dev)
            clip_loss_cache = []
            pred_mask_cache = []
            

            loss_w_separation_sum = torch.tensor(0.0, device=dev)
            loss_target_gain_sum = torch.tensor(0.0, device=dev)

            skip_image = False
            loss_mask_sum = torch.tensor(0.0, device=dev)

            # 对 5 个文本分别处理
            for textIndex in range(1, 6):
                if skip_image:
                    continue
                
                route_prob = None  # 初始化
                
                try:
                    # 加载兴趣图 B（论文的 B_f）
                    binaryInterestedRegions = utils.get_single_train_image(
                        patchPrePath + "association/IVT_LLVIP_2000_imageIndex_" + image_id
                        + "_textIndex_" + str(textIndex) + "/Final_Finetuned_BinaryInterestedMap.png"
                    )
                except Exception as ex:
                    with open(os.path.join(args.save_loss_dir, "bad_images.txt"), "a") as f:
                        f.write(f"{time.ctime()}  image_id={image_id}  textIndex={textIndex}  err={repr(ex)}\n")
                    skip_image = True
                    break

                binaryInterestedRegions = F.interpolate(
                    binaryInterestedRegions, scale_factor=args.input_scale, mode='nearest'
                ).to(dev).float()
                binaryNonInterestedRegions = 1.0 - binaryInterestedRegions

                # 加载文本
                text_path = patchPrePath + "text/" + image_id + "_" + str(textIndex) + ".txt"
                with open(text_path, 'r') as f:
                    description = f.readline().strip()

                with torch.no_grad(), torch.amp.autocast(device_type="cuda", enabled=USE_AMP):
                    text_tokens = clip.tokenize([description]).to(dev)
                    text_features = clip_model.encode_text(text_tokens).float()
                    text_features = F.normalize(text_features, dim=-1)
                
                pred_mask_logit = text_region_net(
                    image_vi,
                    image_ir,
                    text_features
                )

                # logits -> probability
                pred_mask_prob = torch.sigmoid(pred_mask_logit)

                # ===== 生成 Full Mask（用于模型输入）=====
                out_hw = image_vi.shape[-2:]

                # ===== 主融合网络使用“GT -> Pred”渐进过渡，而不是硬切换 =====
                used_mask = (1.0 - mix_ratio) * binaryInterestedRegions + mix_ratio * pred_mask_prob

                # 先裁剪，防止异常值
                used_mask = used_mask.clamp(0.0, 1.0)

                # 先别压得太狠
                used_mask = used_mask.pow(2.0)

                # 阈值也放松一点，避免早期 mask 被截成碎块
                used_mask = torch.where(used_mask > 0.10, used_mask, torch.zeros_like(used_mask))

                text_masks_for_model = used_mask
                with torch.amp.autocast(device_type="cuda", enabled=USE_AMP):
                    fusedImage, attn_vis, attn_ir, w, logit = r2t_fusion_model(
                        vis=image_vi, 
                        ir=image_ir,
                        text_features=text_features,
                        text_masks=text_masks_for_model
                    )

                    out_hw = fusedImage.shape[-2:]
                    w = ensure_map_1ch(w, out_hw, dev, fill=0.5)
                    
                    logit = ensure_map_1ch(logit, out_hw, dev, fill=0.0)

                    if (
                        (not torch.isfinite(fusedImage).all()) or
                        (not torch.isfinite(w).all()) or
                        (not torch.isfinite(logit).all()) or
                        (not torch.isfinite(pred_mask_logit).all())
                    ):
                        print(
                            f"[TensorNaN] step={global_step} image={image_id} textIndex={textIndex} "
                            f"fused_finite={torch.isfinite(fusedImage).all().item()} "
                            f"w_finite={torch.isfinite(w).all().item()} "
                            f"logit_finite={torch.isfinite(logit).all().item()} "
                            f"mask_finite={torch.isfinite(pred_mask_logit).all().item()}"
                        )
                        skip_image = True
                        break

                    fused_cache.append(fusedImage)  # fusedImage 和 w 需要保留计算图参与求导 ，去掉 .detach()
                    w_cache.append(w)               # 去掉 .detach()
                    logit_cache.append(logit) # 这个不用算loss，留着detach
                    mask_cache.append(binaryInterestedRegions.detach())
                    pred_mask_cache.append(pred_mask_logit)

                    # ===== 区域感知 CLIP 语义对齐损失 =====
                    with torch.amp.autocast(device_type="cuda", enabled=False):
                        fused3 = fusedImage.clamp(0, 1).float()
                        if fused3.shape[1] == 1:
                            fused3 = fused3.repeat(1, 3, 1, 1)

                        # ------------------------------------------------------------------
                        # 1) 构造 region-aware 的 m_clip
                        #    这里沿用你主损失里的 GT -> Pred 退火策略，但对 CLIP 这条支路 detach，
                        #    避免 CLIP 反向去污染 mask 分支。
                        # ------------------------------------------------------------------
                        pred_prob_clip = torch.sigmoid(pred_mask_logit).detach().float()
                        gt_mask_clip = binaryInterestedRegions.detach().float()

                        if epoch < 3:
                            alpha_mask_clip = 1.0
                        elif epoch < 8:
                            alpha_mask_clip = max(0.0, 1.0 - (epoch - 3) / 5.0)
                        else:
                            alpha_mask_clip = 0.0

                        m_clip = alpha_mask_clip * gt_mask_clip + (1.0 - alpha_mask_clip) * pred_prob_clip
                        m_clip = torch.clamp(m_clip, 0.0, 1.0)

                        # 保证尺寸和 fused3 一致
                        if m_clip.shape[-2:] != fused3.shape[-2:]:
                            m_clip = F.interpolate(m_clip, size=fused3.shape[-2:], mode="bilinear", align_corners=False)

                        # ------------------------------------------------------------------
                        # 2) 区域感知加权
                        #    目标区权重=1.0，背景保留 30% 亮度，避免纯黑伪影破坏 CLIP 的输入分布
                        # ------------------------------------------------------------------
                        region_fused3 = fused3 * (0.20 + 0.80 * m_clip)

                        # ------------------------------------------------------------------
                        # 3) CLIP 标准预处理
                        # ------------------------------------------------------------------
                        region_fused3 = F.interpolate(region_fused3, size=(224, 224), mode="bilinear", align_corners=False)

                        clip_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1)
                        clip_std  = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1)
                        region_fused3 = (region_fused3 - clip_mean) / clip_std

                        fused_embed = clip_model.encode_image(region_fused3.float()).float()
                        fused_embed = F.normalize(fused_embed, dim=-1)

                        # 仍然是负余弦相似度；只是现在相似度主要由目标区域决定
                        loss_clip_align = -(fused_embed * text_features).sum(dim=-1).mean()

                    clip_loss_cache.append(loss_clip_align)
                    #计算了融合网络的所有核心损失
                    
                    with torch.amp.autocast(device_type="cuda", enabled=False):
                        ir3 = image_ir.repeat(1, 3, 1, 1).float()
                        f_loss = fusedImage.float() if fusedImage.shape[1] == 3 else fusedImage.repeat(1, 3, 1, 1).float()
                        image_vi_fp = image_vi.float()
                        w_fp = w.float()
                        pred_mask_logit_fp = pred_mask_logit.float()
                        binaryInterestedRegions_fp = binaryInterestedRegions.float()

                        pred_prob_detached = torch.sigmoid(pred_mask_logit_fp).detach()

                        if epoch < 3:
                            alpha_mask = 1.0
                        elif epoch < 8:
                            alpha_mask = max(0.0, 1.0 - (epoch - 3) / 5.0)
                        else:
                            alpha_mask = 0.0

                        m_target = alpha_mask * binaryInterestedRegions_fp.detach() + (1.0 - alpha_mask) * pred_prob_detached
                        m_target = torch.clamp(m_target, 0.0, 1.0)
                        m_bg = torch.clamp(1.0 - m_target, 0.0, 1.0)

                        highlight_target = torch.max(ir3, image_vi_fp).detach()

                        eps = 1e-6
                        area_target = m_target.sum() + eps
                        area_bg = m_bg.sum() + eps

                        grad_f = gradient(f_loss)
                        grad_vi = gradient(image_vi_fp)
                        grad_ir = gradient(ir3)
                        target_ideal_grad = 0.8 * grad_vi + 0.2 * grad_ir

                        loss_target_bright = (((f_loss - highlight_target) ** 2) * m_target).sum() / area_target
                        loss_target_detail = (torch.abs(grad_f - target_ideal_grad) * m_target).sum() / area_target
                        interestedLoss = 10.0 * loss_target_bright + 1.0 * loss_target_detail

                        loss_bg_bright = (((f_loss - image_vi_fp) ** 2) * m_bg).sum() / area_bg
                        loss_bg_detail = (torch.abs(grad_f - grad_vi) * m_bg).sum() / area_bg
                        nonInterestedLoss = 2.0 * loss_bg_bright + 2.0 * loss_bg_detail

                        loss_mask_bce = F.binary_cross_entropy_with_logits(pred_mask_logit_fp, binaryInterestedRegions_fp)

                        pred_mask_prob_fp = torch.sigmoid(pred_mask_logit_fp)
                        gt_area = binaryInterestedRegions_fp.sum()
                        if gt_area.item() > 1e-6:
                            intersection = (pred_mask_prob_fp * binaryInterestedRegions_fp).sum()
                            dice = 1 - (2 * intersection + 1e-6) / (
                                pred_mask_prob_fp.sum() + binaryInterestedRegions_fp.sum() + 1e-6
                            )
                            loss_mask_i = loss_mask_bce + dice
                        else:
                            loss_mask_i = loss_mask_bce

                        w_in_mean = (w_fp * m_target).sum() / area_target
                        w_out_mean = (w_fp * m_bg).sum() / area_bg
                        loss_w_separation = F.relu(0.12 - (w_out_mean - w_in_mean)) ** 2

                        if fusedImage.shape[1] == 3:
                            fused_lum = 0.2989 * f_loss[:, 0:1] + 0.5870 * f_loss[:, 1:2] + 0.1140 * f_loss[:, 2:3]
                        else:
                            fused_lum = f_loss

                        vis_lum = 0.2989 * image_vi_fp[:, 0:1] + 0.5870 * image_vi_fp[:, 1:2] + 0.1140 * image_vi_fp[:, 2:3]
                        target_gain_value = (((fused_lum - vis_lum) * m_target).sum() / area_target)
                        loss_target_gain = F.relu(0.08 - target_gain_value) ** 2

                     # ===== 把主图像损失和 mask 损失真正累加回总损失 =====
                    sum_interestedLoss += interestedLoss
                    sum_nonInterestedLoss += nonInterestedLoss
                    loss_mask_sum += loss_mask_i

                    # ===== 辅助损失累加 =====
                    loss_w_separation_sum += loss_w_separation
                    loss_target_gain_sum += loss_target_gain

                    # 保存可视化
                    if textIndex in SAVE_TEXTINDICES and ((global_step + 1) % SAVE_INTERVAL == 0):
                        save_dir = os.path.join(args.save_loss_dir, "pic_fusion_triplet",
                                                f"epoch_{epoch+1}", f"step_{global_step+1}")
                        os.makedirs(save_dir, exist_ok=True)

                        # ✅ 光度与色度解耦渲染 (Luminance-Chrominance Decoupling)
                        # 直接上色融合图，保持视觉美感同时忠实反映融合结果。用可见光图的色调给融合图上色，确保高亮区域既突出又自然。
                        fused_for_draw = fusedImage.detach()
                        fused_color = colorize_fused_with_vis(fused_for_draw, image_vi)
                        pred_mask_prob = torch.sigmoid(pred_mask_logit)

                        save_fusion_canvas_annotated(
                            image_ir=image_ir,
                            image_vi=image_vi,
                            mask=pred_mask_prob.detach(),
                            fused=fused_color,
                            save_path=os.path.join(save_dir, f"{image_id}_t{textIndex}.png"),
                            image_id=image_id,
                            epoch=epoch+1,
                            global_step=global_step+1,
                            textIndex=textIndex,
                            description=description
                        )

                        # ===== 新增：保存mask原图 =====
                        mask_dir = os.path.join(args.save_loss_dir, "mask_vis", f"step_{global_step+1}")
                        os.makedirs(mask_dir, exist_ok=True)

                        mask_pred = pred_mask_prob[0, 0].detach().cpu()
                        mask_gt = binaryInterestedRegions[0, 0].detach().cpu()

                        plt.imsave(
                            os.path.join(mask_dir, f"{image_id}_t{textIndex}_pred.png"),
                            mask_pred.numpy(),
                            cmap='gray',
                            vmin=0, vmax=1
                        )

                        plt.imsave(
                            os.path.join(mask_dir, f"{image_id}_t{textIndex}_gt.png"),
                            mask_gt.numpy(),
                            cmap='gray',
                            vmin=0, vmax=1
                        )

                        print(f"\n=== Mask Stats at step {global_step+1} ===")
                        print(f"Image: {image_id}, textIndex={textIndex}")
                        print(f"pred_prob: mean={pred_mask_prob.mean().item():.4f}, max={pred_mask_prob.max().item():.4f}")
                        print(f"gt       : mean={binaryInterestedRegions.mean().item():.4f}, max={binaryInterestedRegions.max().item():.4f}")
                        print("=" * 30)
                    

            if skip_image:
                continue
            
            # ===== 多文本差异约束 =====
            loss_text_separation = torch.tensor(0.0, device=dev)
            loss_w_text_sep = torch.tensor(0.0, device=dev)
            loss_mask_sep = torch.tensor(0.0, device=dev)
            loss_logit_text_sep = torch.tensor(0.0, device=dev)  # ✅ 新增 Logit 约束初始化

            fusion_diff_score = 0.0
            mask_diff_score = 0.0
            w_diff_score = 0.0                               # ✅ 新增：打印 w 的差异程度、
            logit_diff_score = 0.0                           # ✅ 新增 Logit 差异观测

            # 1) fused 输出差异：不同文本下的最终融合结果不要完全一样
            if len(fused_cache) >= 2:
                pair_vals = []
                for a in range(len(fused_cache)):
                    for b in range(a + 1, len(fused_cache)):
                        pair_vals.append(torch.abs(fused_cache[a] - fused_cache[b]).mean())

                if len(pair_vals) > 0:
                    mean_pair_diff = torch.stack(pair_vals).mean()
                    fusion_diff_score = mean_pair_diff.item()
                    # 目标：不同文本下的融合图平均至少拉开到 0.02
                    loss_text_separation = F.relu(0.02 - mean_pair_diff) ** 2

            # 2) pred_mask 差异：既观测，也作为轻量约束
            if len(pred_mask_cache) >= 2:
                mask_pair_vals = []
                prob_masks = [torch.sigmoid(m) for m in pred_mask_cache]
                for a in range(len(prob_masks)):
                    for b in range(a + 1, len(prob_masks)):
                        mask_pair_vals.append(torch.abs(prob_masks[a] - prob_masks[b]).mean())

                if len(mask_pair_vals) > 0:
                    mean_mask_diff = torch.stack(mask_pair_vals).mean()
                    mask_diff_score = mean_mask_diff.item()
                    loss_mask_sep = F.relu(0.03 - mean_mask_diff) ** 2

            # 3) ✅ 新增：w 图差异约束
            # 当前你的核心问题是：mask 有点变化，但 w/fusion 仍然几乎不变
            # 所以直接要求“同一张图、不同文本下的 w 图不能塌成一张”
            if len(w_cache) >= 2:
                w_pair_vals = []
                for a in range(len(w_cache)):
                    for b in range(a + 1, len(w_cache)):
                        w_pair_vals.append(torch.abs(w_cache[a] - w_cache[b]).mean())

                if len(w_pair_vals) > 0:
                    mean_w_diff = torch.stack(w_pair_vals).mean()
                    w_diff_score = mean_w_diff.item()
                    # 目标：不同文本下的 w 平均至少拉开到 0.03
                    loss_w_text_sep = F.relu(0.03 - mean_w_diff) ** 2

            if global_step % DEBUG_VERBOSE_EVERY == 0:
                print(
                    f"[MultiTextDiff] image={image_id} "
                    f"fusion_l1={fusion_diff_score:.4f} "
                    f"mask_l1={mask_diff_score:.4f} "
                    f"w_l1={w_diff_score:.4f}"
                )
            # 4) ✅ 新增：logit 空间直接排斥，跳过 Sigmoid 的梯度饱和区
            if len(logit_cache) >= 2:
                logit_pair_vals = []
                for a in range(len(logit_cache)):
                    for b in range(a + 1, len(logit_cache)):
                        logit_pair_vals.append(torch.abs(logit_cache[a] - logit_cache[b]).mean())

                if len(logit_pair_vals) > 0:
                    mean_logit_diff = torch.stack(logit_pair_vals).mean()
                    logit_diff_score = mean_logit_diff.item()
                    # 目标：不同文本下的 logit 至少拉开一点
                    loss_logit_text_sep = F.relu(0.20 - mean_logit_diff) ** 2

            # ✅ 【新增：求 5 句话的平均惩罚分】
            # loss_diversity = loss_diversity_sum / 5.0
            # loss_entropy = loss_entropy_sum / 5.0
            # loss_exclusive = loss_exclusive_sum / 5.0
            loss_diversity = torch.tensor(0.0, device=dev)
            loss_entropy = torch.tensor(0.0, device=dev)
            loss_exclusive = torch.tensor(0.0, device=dev)
            loss_mask = loss_mask_sum / 5.0

            loss_w_separation_mean = loss_w_separation_sum / 5.0
            loss_target_gain_mean = loss_target_gain_sum / 5.0

            if global_step % DEBUG_VERBOSE_EVERY == 0:
                print(
                    f"[AuxLossRaw] "
                    f"w_sep_sum={loss_w_separation_sum.item():.6f} "
                    f"target_gain_sum={loss_target_gain_sum.item():.6f}"
                )

                print(
                    f"[AuxLossMean] "
                    f"w_sep={loss_w_separation_mean.item():.6f} "
                    f"target_gain={loss_target_gain_mean.item():.6f} "
                    f"text_sep={loss_text_separation.item():.6f} "
                    f"w_text_sep={loss_w_text_sep.item():.6f}"
                )
                
            # ===== 计算 image 级别的总损失 =====
            image_total_loss = sum_interestedLoss + sum_nonInterestedLoss


            # ===== CLIP 对齐损失平均 =====
            loss_clip_align_mean = torch.stack(clip_loss_cache).mean()

            # ===== w 的精准监督 =====
            eps = 1e-6
            target_std = 0.25
            w_std_list = []

            for w, m_txt, m_gt_i in zip(w_cache, pred_mask_cache, mask_cache):
                m_txt = torch.sigmoid(m_txt)
                m_eval = torch.clamp(m_txt + m_gt_i, 0, 1)   # 不再用全体文本的 union mask
                area = m_eval.sum() + eps
                w_mean_loc = (w * m_eval).sum() / area
                w_var_loc = (((w - w_mean_loc) ** 2) * m_eval).sum() / area
                w_std_list.append(torch.sqrt(w_var_loc + 1e-6))

            if len(w_std_list) > 0:
                w_std = torch.stack(w_std_list).mean()
            else:
                w_std = torch.tensor(0.0, device=dev)

            loss_var = F.relu(target_std - w_std) ** 2
            w_mean = torch.stack([w.mean() for w in w_cache]).mean()

            # ===== 新增：mask 面积正则（轻量）=====
            # 目的：防止 pred_mask 无脑外扩成一大片
            # pred_mask_prob_list = [torch.sigmoid(m) for m in pred_mask_cache]
            # if len(pred_mask_prob_list) > 0:
            #     loss_mask_area = torch.stack([m.mean() for m in pred_mask_prob_list]).mean()
            # else:
            #     loss_mask_area = torch.tensor(0.0, device=dev)
            # ===== 最终损失 =====
            lambda_img_total = 1.0
            lambda_clip = 0.5
            lambda_var = 8.0
            lambda_diversity = 0.0
            lambda_entropy = 0.0
            lambda_exclusive = 0.0
            lambda_w_sep = 3.0
            lambda_target_gain = 4.0

            lambda_text_sep = 10.0      # 先别用 30，太猛
            lambda_w_text_sep = 6.0     # 先别用 10，保守一点
            lambda_logit_text_sep = 4.0    # ✅ 新增：Logit 分离权重
            lambda_mask = 4.0
            lambda_mask_sep = 0.3

            final_loss = (
                lambda_img_total * image_total_loss
                + lambda_clip * loss_clip_align_mean
                + lambda_var * loss_var
                + lambda_diversity * loss_diversity
                + lambda_entropy * loss_entropy
                + lambda_exclusive * loss_exclusive
                + lambda_w_sep * loss_w_separation_mean
                + lambda_target_gain * loss_target_gain_mean
                + lambda_text_sep * loss_text_separation
                + lambda_w_text_sep * loss_w_text_sep
                + lambda_logit_text_sep * loss_logit_text_sep  # ✅ 挂载到总 Loss
                + lambda_mask * loss_mask
                + lambda_mask_sep * loss_mask_sep
            )
            if global_step % DEBUG_VERBOSE_EVERY == 0:
                if USE_AMP:
                    print(f"[LossCheck] final_loss={safe_item(final_loss):.6f}, scaler_scale={scaler.get_scale()}")
                else:
                    print(f"[LossCheck] final_loss={safe_item(final_loss):.6f}, scaler_scale=FP32")
            if not torch.isfinite(final_loss):
                print(
                    f"[NaNSkip] step={global_step} "
                    f"final={final_loss.item() if torch.is_tensor(final_loss) else final_loss}"
                )
                optimizer.zero_grad(set_to_none=True)
                continue
            # 反向传播
            if USE_AMP:
                scaler.scale(final_loss).backward()
                scaler.unscale_(optimizer)
            else:
                final_loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(r2t_fusion_model.parameters(), max_norm=1.0)
            torch.nn.utils.clip_grad_norm_(text_region_net.parameters(), max_norm=1.0)

            # 更新参数
            if USE_AMP:
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() < 1.0:
                    print(f"[ScalerTooSmall] step={global_step}, scale={scaler.get_scale()}")
            else:
                optimizer.step()

            global_step += 1

            # 打印日志
            if global_step % PRINT_EVERY == 0:
                print(
                    f"[step {global_step}] "
                    f"final={safe_item(final_loss):.4f} "
                    f"img={safe_item(image_total_loss):.4f} "
                    f"clip={safe_item(loss_clip_align_mean):.4f} "
                    f"w_std={safe_item(w_std):.5f} "
                    f"w_mean={safe_item(w_mean):.4f} "
                    f"w_sep={safe_item(loss_w_separation_mean):.5f} "
                    f"gain={safe_item(loss_target_gain_mean):.5f} "
                    f"text_sep={safe_item(loss_text_separation):.5f} "
                    f"w_text_sep={safe_item(loss_w_text_sep):.5f}"
                )
            # ✅ 【新增】：每 500 步强行保存一次模型，再也不怕突然崩溃了！
            if global_step % 500 == 0:
                step_path = os.path.join(
                    args.save_model_dir,
                    f"R2T_Fusion_step_{global_step}.model",
                )
                torch.save({
                    'epoch': epoch,
                    'global_step': global_step,
                    'model': {k: v.detach().cpu() for k, v in r2t_fusion_model.state_dict().items()},
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'scaler': scaler.state_dict() if scaler is not None else None,
                    'args': export_args_dict(args),
                    'text_region_net': {k: v.detach().cpu() for k, v in text_region_net.state_dict().items()},
                }, step_path)
                print(f"👉 [Backup] Model saved at step {global_step}")

            # 记录损失
            Record_matrix_total_loss.append(final_loss.detach().item())
            Record_matrix_content_loss.append(0.0) 
            Record_matrix_decomposition_loss.append(0.0)

            # 清理缓存
            del fused_cache, w_cache, mask_cache, logit_cache, pred_mask_cache, clip_loss_cache
            # torch.cuda.empty_cache()

        # 每个 epoch 结束保存 checkpoint
    last_path = os.path.join(args.save_model_dir, "R2T_Fusion_last.model")
        torch.save({
            'epoch': epoch,
            'global_step': global_step,
            'model': {k: v.detach().cpu() for k, v in r2t_fusion_model.state_dict().items()},
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'scaler': scaler.state_dict() if scaler is not None else None,
            'args': export_args_dict(args),
            'text_region_net': {k: v.detach().cpu() for k, v in text_region_net.state_dict().items()},
        }, last_path)
        scheduler.step()
        if stop_training:
            break

    print("\nDone, trained model saved!")


if __name__ == "__main__":
    apply_training_args(parse_training_args())
    main()
