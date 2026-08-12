"""TRM ablation variant of the Restormer-based R2T-Fusion network.

This keeps the base fusion logit only at the text-image fusion point. It is
included because existing evaluation scripts and ablation checkpoints used
this exact variant. See NOTICE.md for upstream attribution.
"""

import torch
import math
import torch.nn as nn
from torch.nn.init import _calculate_fan_in_and_fan_out
import torch.nn.functional as F
from einops import rearrange
import numbers

# =============================================================================
# --- 开始替换：从第一个文件迁移的 Restormer 组件 ---
# 以下类从第一个文件迁移，替换了原始的 Swin Transformer 组件
# =============================================================================

def drop_path(x, drop_prob: float = 0., training: bool = False):
    """
    随机深度/随机路径丢弃
    x: 输入数据
    drop_prob: 丢弃概率（0-1），表示多大概率跳过这个层
    training: 是否在训练模式
    """    
    if drop_prob == 0. or not training:
        return x        # 测试时或概率为0时，正常通过
    keep_prob = 1 - drop_prob    # 保留概率（比如0.9）
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    output = x.div(keep_prob) * random_tensor
    return output

class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)

# --- LayerNorm (Restormer版本) ---
def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')
def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)

class BiasFree_LayerNorm(nn.Module):    #只做缩放，不做中心化！
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()  # 调用父类的初始化方法
        if isinstance(normalized_shape, numbers.Integral):  # 如果 normalized_shape 是整数
            normalized_shape = (normalized_shape,)  # 转换为元组
        normalized_shape = torch.Size(normalized_shape)  # 转换为 torch.Size 类型

        assert len(normalized_shape) == 1  # 确保 normalized_shape 是一维的

        self.weight = nn.Parameter(torch.ones(normalized_shape))  # 初始化可学习的缩放参数
        self.normalized_shape = normalized_shape  # 保存归一化的形状

    def forward(self, x):
        # x 形状: [B, L, C] 其中 L = H×W
        # var(-1): 在最后一个维度（通道维度）计算方差
        sigma = x.var(-1, keepdim=True, unbiased=False)     # 方差  dim = -1 最后一个维度
         # 归一化公式: x / sqrt(方差 + ε) * weight
        return x / torch.sqrt(sigma+1e-5) * self.weight

class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):                       # normalized_shape = 32
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)              # (32,) <class 'tuple'>
        normalized_shape = torch.Size(normalized_shape)         # torch.Size([32]) <class 'torch.Size'>

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))         # 多了偏置
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)       # 通道维度均值
        sigma = x.var(-1, keepdim=True, unbiased=False)
         # 完整的LayerNorm公式:
        # (x - μ) / sqrt(σ² + ε) * γ + β
        return (x - mu) / torch.sqrt(sigma+1e-5) * self.weight + self.bias

class LayerNorm(nn.Module):
    """
    LN适合小批量任务（适用于 NLP（Transformer）、RNN（序列任务）），在单个样本的 C, H, W)维度计算均值和方差；同一样本的不同通道共享均值和方差
    BN适合大批量任务（适用于 CNN），在 batch维度跨样本计算均值和方差；同一通道的不同样本共享均值和方差
    """
    def __init__(self, dim, LayerNorm_type):        # dim = 32, LayerNorm_type = 'WithBias'
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
         # x 形状: [B, C, H, W]
        h, w = x.shape[-2:]                         # h, w = 512, 640
        return to_4d(self.body(to_3d(x)), h, w)     # to_3d(x) = (1, 512*640, 32)  to_4d（x)= (1, 32, 512, 640)

# --- Attention (Restormer版本) ---
class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias):                           # dim = 24, num_heads = 2, bias = false
        super(Attention, self).__init__()
        self.num_heads = num_heads
        # 可学习的温度参数（缩放因子），每个头独立
        # 形状: [num_heads, 1, 1]，可广播到每个头 用于缩放注意力分数，防止softmax梯度消失
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim*3, kernel_size=1, bias=bias)    #输入32通道，输出96通道，1×1卷积 = 只混合通道，不改变图片大小
        self.qkv_dwconv = nn.Conv2d(
            dim*3, dim*3, kernel_size=3, stride=1, padding=1, groups=dim*3, bias=bias)  #每个通道独立计算 → 保持通道独立性、相当于：96个图层，每个图层用自己的滤镜处理
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)    #把32个图层的信息重新混合

    def forward(self, x):
        b, c, h, w = x.shape                # (1, 24, 512, 640)

        qkv = self.qkv_dwconv(self.qkv(x))  # (1, 72, 512, 640)
        q, k, v = qkv.chunk(3, dim=1)       # (q, k, v).shape = (1, 24, 512, 640)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)',            # （每个头的通道数）c = 4(和变量c无关？);(1, 24, 512, 640)->(1, 2, 12, 512*640)
                      head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)    #(1, 2, 12, 288*384)

        attn = (q @ k.transpose(-2, -1)) * self.temperature     #(1, 2, 12, 12)
        # @: 矩阵乘法       k.transpose(-2, -1): (b, head, c, h*w)->(b, head, h*w, c)
        # attn.shape = (b, head, c, c)                          # attn.shape = (1, 2, 12, 12)
        attn = attn.softmax(dim=-1)                             # 最里面的维度元素相加为1

        out = (attn @ v)        # (b, head, c, c) @ (b, head, c, h*w)-->(b, head, c, h*w)  (1, 8, 4, 288*384)

        out = rearrange(out, 'b head c (h w) -> b (head c) h w',    # out.shape = (1, 32, 288, 384)
                        head=self.num_heads, h=h, w=w)

        out = self.project_out(out)
        return out

# --- FeedForward (Restormer版本) ---
## Gated-Dconv Feed-Forward Network (GDFN)  门控前馈网络
class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):            # dim = 24, ffn_expansion_factor = 2,（前馈网络扩展因子，它决定了FFN中间隐藏层的大小）， bias=False
        super(FeedForward, self).__init__()

        hidden_features = int(dim * ffn_expansion_factor)  # 计算隐藏层特征维度 (24 * 2 = 48)

        self.project_in = nn.Conv2d(
            dim, hidden_features * 2, kernel_size=1, bias=bias)  # 输入投影层

        self.dwconv = nn.Conv2d(hidden_features * 2, hidden_features * 2, kernel_size=3,
                                stride=1, padding=1, groups=hidden_features * 2, bias=bias)  # 3×3深度可分离卷积，groups=256：每个通道独立卷积，不混合通道信息

        self.project_out = nn.Conv2d(
            hidden_features, dim, kernel_size=1, bias=bias)  # 输出投影层

    def forward(self, x):
        x = self.project_in(x)      #[B, 96, H, W]  # 24×2×2 = 96 
        x1, x2 = self.dwconv(x).chunk(2, dim=1)     #x1: [B, 48, H, W], x2: [B, 48, H, W]
        x = F.gelu(x1) * x2         # 门控 [B, 48, H, W]
        x = self.project_out(x)     # [B, 24, H, W]
        return x

# --- TransformerBlock (Restormer版本) ---
class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        # dim = 24
        # num_heads = 4
        # ffn_expansion_factor = 2
        # bias=False
        # LayerNorm_type='WithBias'
        super(TransformerBlock, self).__init__()

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)     # 前馈神经网络

    def forward(self, x):
        # 第一部分：注意力加工
        # x先标准化，再计算注意力，然后加回原始x（残差连接）
        x = x + self.attn(self.norm1(x))         # x.shape = (1, 32, 288, 384)
        # 相当于：原信号 + 注意力修正
        
        # 第二部分：前馈网络加工
        # 再次标准化，通过前馈网络，加回原信号
        x = x + self.ffn(self.norm2(x))
        # 相当于：原信号 + 特征增强

        return x                                        # x.shape = (1, 32, 288, 384)

# =============================================================================
# --- 结束替换 ---
# =============================================================================


# --- 以下为原始 TextFusionNet 中的其他组件，大部分保持不变 ---
class TextImageCrossAttention(nn.Module):
    def __init__(self, dim_img, dim_txt, num_heads=2):
        super().__init__()
        # ===== 文本对 VIS / IR 分别调制，避免两模态被同一个 gate 同向缩放 =====
        self.text_proj_vis = nn.Linear(dim_txt, dim_img)
        self.text_proj_ir  = nn.Linear(dim_txt, dim_img)

        # ===== VIS / IR 分别生成空间注意力，不再共用同一个 attention 头 =====
        self.conv_attn_vis = nn.Conv2d(dim_img, 1, kernel_size=1)
        self.conv_attn_ir  = nn.Conv2d(dim_img, 1, kernel_size=1)

        # ===== 基础融合权重：只由图像决定 =====
        self.w_base_reduce = nn.Conv2d(dim_img * 3, dim_img, kernel_size=1, bias=False)
        self.w_base_net = nn.Sequential(
            nn.Conv2d(dim_img, dim_img, 3, padding=1, groups=dim_img, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim_img, 1, 1, bias=True)
        )

        # ===== 文本残差分支：专门负责“不同文本时怎么改 w” =====
        self.text_to_delta = nn.Sequential(
            nn.Linear(dim_txt, dim_img * 2),
            nn.ReLU(inplace=True),
            nn.Linear(dim_img * 2, dim_img * 2)
        )

        self.delta_reduce = nn.Conv2d(dim_img * 3, dim_img, kernel_size=1, bias=False)
        self.delta_net = nn.Sequential(
            nn.Conv2d(dim_img, dim_img, 3, padding=1, groups=dim_img, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim_img, 1, 1, bias=True)
        )

        # ===== decoder 之外，这里再留一个文本控制强度参数 =====
        self.delta_scale = nn.Parameter(torch.tensor(1.5))

        # ===== 可学习温度 =====
        self.w_temp = nn.Parameter(torch.tensor(2.0))

        # ===== mask 相关接口先保留，但当前训练传 None，不参与主分支 =====
        self.mask_channels = 1
        self.mask_scale = nn.Parameter(torch.tensor(1.0))
        self.w_in_reduce = nn.Conv2d(dim_img + self.mask_channels, dim_img, 1, bias=False)
        with torch.no_grad():
            self.w_in_reduce.weight.zero_()
            for i in range(dim_img):
                self.w_in_reduce.weight[i, i, 0, 0] = 1.0

        # ===== 初始化：基础 w 先更看重“模态差异”，文本残差从小幅开始 =====
        with torch.no_grad():
            self.w_base_reduce.weight.zero_()
            self.delta_reduce.weight.zero_()
            for i in range(dim_img):
                # [vis_enhanced, ir_enhanced, vis_enhanced - ir_enhanced]
                self.w_base_reduce.weight[i, 2 * dim_img + i, 0, 0] = 1.0
                self.delta_reduce.weight[i, 2 * dim_img + i, 0, 0] = 1.0

        nn.init.normal_(self.w_base_net[-1].weight, mean=0.0, std=0.02)
        nn.init.constant_(self.w_base_net[-1].bias, 0.0)

        nn.init.normal_(self.delta_net[-1].weight, mean=0.0, std=0.02)
        nn.init.constant_(self.delta_net[-1].bias, 0.0)

        nn.init.normal_(self.text_to_delta[-1].weight, mean=0.0, std=0.02)
        nn.init.constant_(self.text_to_delta[-1].bias, 0.0)


    def forward(self, x_vis, x_ir, text_features, text_masks=None, return_attn=False):
        """
        x_vis, x_ir: [B, C, H, W]
        text_features: [B, dim_txt]
        """
        assert text_features.dim() == 2, f"text_features must be [B, C], got {text_features.shape}"
        assert x_vis.shape == x_ir.shape, f"x_vis/x_ir shape mismatch: {x_vis.shape} vs {x_ir.shape}"

        B, C, H, W = x_vis.shape

        # dtype / device 对齐
        text_features = text_features.to(x_vis.dtype).to(x_vis.device)

        # ===== 文本分别调制 VIS / IR =====
        text_gate_vis = 1.0 + torch.tanh(self.text_proj_vis(text_features))
        text_gate_ir  = 1.0 + torch.tanh(self.text_proj_ir(text_features))

        text_gate_vis = text_gate_vis.view(B, C, 1, 1)
        text_gate_ir  = text_gate_ir.view(B, C, 1, 1)

        vis_text = x_vis * text_gate_vis
        ir_text  = x_ir  * text_gate_ir

        # ===== VIS / IR 分别生成空间注意力 =====
        attn_vis = torch.sigmoid(self.conv_attn_vis(vis_text))   # [B,1,H,W]
        attn_ir  = torch.sigmoid(self.conv_attn_ir(ir_text))    # [B,1,H,W]

        vis_enhanced = x_vis * attn_vis
        ir_enhanced  = x_ir  * attn_ir

        # ===== 公共图像特征：显式保留模态差异 =====
        joint_feat = torch.cat(
            [vis_enhanced, ir_enhanced, vis_enhanced - ir_enhanced],
            dim=1
        )  # [B, 3C, H, W]

        # ------------------------------------------------------------------
        # 1) 基础融合权重 w_base：只由图像决定
        # ------------------------------------------------------------------
        base_feat = self.w_base_reduce(joint_feat)              # [B, C, H, W]

        # 当前训练先不使用 text_masks 注入；若未来恢复，也只加到 base_feat 上
        if text_masks is not None:
            text_masks = text_masks.to(base_feat.dtype).to(base_feat.device)
            if text_masks.shape[-2:] != (H, W):
                text_masks = F.interpolate(text_masks, size=(H, W), mode="bilinear", align_corners=False)
            base_feat = torch.cat([base_feat, self.mask_scale * text_masks], dim=1)
            base_feat = self.w_in_reduce(base_feat)

        base_logit = self.w_base_net(base_feat)                 # [B, 1, H, W]
        temp = torch.clamp(self.w_temp, 1.0, 6.0)
        w_base = torch.sigmoid(temp * base_logit)               # [B, 1, H, W]

        # ------------------------------------------------------------------
        # 2) 文本残差项 delta_w：专门负责“不同文本时怎么改”
        # ------------------------------------------------------------------
        delta_feat = self.delta_reduce(joint_feat)              # [B, C, H, W]

        delta_cond = self.text_to_delta(text_features)          # [B, 2C]
        gamma, beta = delta_cond.chunk(2, dim=1)
        gamma = gamma.view(B, C, 1, 1)
        beta  = beta.view(B, C, 1, 1)

        # 用残差式 FiLM，让文本控制是“可学习修正”，不是硬覆盖
        delta_feat = delta_feat + 0.5 * (gamma * delta_feat + beta)

        delta_logit = self.delta_net(delta_feat)                # [B, 1, H, W]

        # 用 logit 空间相加：文本直接改 w，而不是只做弱调制
        w_base_safe = w_base.clamp(1e-4, 1.0 - 1e-4)
        base_logit_safe = torch.log(w_base_safe / (1.0 - w_base_safe))

        # ===== 核心修改 1：不要让文本效应只在 mask=1 的地方硬乘 =====
        # 旧写法: delta_logit * text_masks
        # 问题: mask 一旦偏弱/偏错，文本残差几乎进不去，最后三条文本只会亮同一片区域
        if text_masks is not None:
            # 给文本残差保留一个最小通路，避免被 mask 完全掐断
            mask_gain = 0.40 + 0.60 * text_masks
        else:
            mask_gain = 1.0

        # ===== 核心修改 2：限制 base_logit 的主导性，放大文本残差的相对作用 =====
        # base_logit_safe = 0.5 * base_logit_safe
        # logit = base_logit_safe + self.delta_scale * delta_logit * mask_gain
        base_logit_safe = 0.5 * base_logit_safe
        logit = base_logit_safe

        w = torch.sigmoid(logit)

        # ===== 文本空间注意力真正进入输出 =====
        alpha = 0.8
        vis_mix = x_vis + alpha * vis_enhanced
        ir_mix  = x_ir  + alpha * ir_enhanced

        fused = w * vis_mix + (1.0 - w) * ir_mix

        if return_attn:
            return fused, attn_vis, attn_ir, w, logit
        else:
            return fused

# --- 修改后的 BasicLayer ---
# 原始的 BasicLayer 依赖 Swin Transformer 的块，现在修改为使用 Restormer 的块。
# 由于 Restormer 的 TransformerBlock 是单输入，我们为两个模态分别创建处理流。
class BasicLayer(nn.Module):
    def __init__(self, dim, depth, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super().__init__()
        self.dim = dim
        self.depth = depth

        # 为 vision 和 ass_vision 两个流分别创建 TransformerBlock 列表
        self.vision_blocks = nn.ModuleList([
            TransformerBlock(dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type)
            for _ in range(depth)
        ])
        self.ass_vision_blocks = nn.ModuleList([
            TransformerBlock(dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type)
            for _ in range(depth)
        ])

    def forward(self, vision, ass_vision):
        # 分别处理两个模态的特征
        for blk_vision, blk_ass in zip(self.vision_blocks, self.ass_vision_blocks):
            vision = blk_vision(vision)
            ass_vision = blk_ass(ass_vision)
        return vision, ass_vision

class PatchEmbed(nn.Module):
    def __init__(self, patch_size=4, in_chans=3, embed_dim=96, kernel_size=None):
        super().__init__()
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        if kernel_size is None:
            kernel_size = patch_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=kernel_size, stride=patch_size,
                              padding=(kernel_size-patch_size+1)//2, padding_mode='reflect')
    def forward(self, x):
        x = self.proj(x)
        return x

class PatchUnEmbed(nn.Module):
    '''
    2025.01.04 修改 ：将文本指导直接注入到图像重建的最后阶段，确保文本信息直接影响每个像素的生成过程。
    “We further introduce a text-conditioned decoder, where textual semantics modulate feature reconstruction via channel-wise affine transformation.”
    '''
    def __init__(
        self,
        patch_size=4,
        out_chans=3,
        embed_dim=96,
        kernel_size=None,
        text_dim=None      # 👈 新增：文本特征维度
    ):
        super().__init__()

        self.out_chans = out_chans
        self.embed_dim = embed_dim

        if kernel_size is None:
            kernel_size = 1

        # ====== 原始 decoder 主干（不动） ======
        self.conv = nn.Conv2d(
            embed_dim,
            out_chans * patch_size**2,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            padding_mode='reflect'
        )
        self.pixel_shuffle = nn.PixelShuffle(patch_size)    #一种通道到空间的维度转换操作，通过智能地重新排列特征图的通道信息来增加空间分辨率。

        # ====== Text-conditioned FiLM ======
        if text_dim is not None:
            self.use_text = True
            # FiLM（Feature-wise Linear Modulation）模块
            # 用于将文本特征转换为对图像特征的缩放和偏移参数
            '''
            输入文本特征: [B, 512]
            MLP第一层: 512 → 192 (96×2)
            ReLU激活: 引入非线性
            MLP第二层: 192 → 192
            输出: γ和β各96维（对应96个特征通道）
            '''
            self.text_mlp = nn.Sequential(
                nn.Linear(text_dim, embed_dim * 2),  # 第一层：扩大维度
                nn.ReLU(inplace=True),               # 非线性激活
                nn.Linear(embed_dim * 2, embed_dim * 2)  # 输出γ和β
            )
            
            nn.init.normal_(self.text_mlp[-1].weight, mean=0.0, std=0.02)
            nn.init.constant_(self.text_mlp[-1].bias, 0.0)
        else:
            self.use_text = False

    def forward(self, x, text_features=None):
        """
        x: [B, C, H, W]
        text_features: [B, text_dim]
        """

        # ====== Text FiLM（关键新增） ======
        if self.use_text and text_features is not None:
            # dtype / device 对齐（前面刚踩过坑）
            text_features = text_features.to(x.dtype).to(x.device)
            
            # 通过MLP将文本特征转换为γ（缩放）和β（偏移）参数
            # gamma_beta 形状: [B, 2C] 其中 C = embed_dim
            gamma_beta = self.text_mlp(text_features)  # [B, 2C]
            # 将结果分成两部分：γ（缩放因子）和 β（偏移量）
            # gamma: [B, C], beta: [B, C]
            gamma, beta = gamma_beta.chunk(2, dim=1)

            # 将一维向量调整为四维张量，以便与图像特征相乘
            # gamma/beta: [B, C, 1, 1] ← 这样可以对每个通道进行独立的缩放和偏移
            gamma = gamma.view(-1, self.embed_dim, 1, 1)
            beta  = beta.view(-1, self.embed_dim, 1, 1)

            # # 用残差式 FiLM，避免 decoder 端被文本一次性拉偏
            x = x + 0.5 * (gamma * x + beta)

        # ====== 原始 decoder 逻辑 ======
        x = self.conv(x)
        x = self.pixel_shuffle(x)
        

        return x


class R2TFusionNet(nn.Module):
    # __init__ 的参数列表已更新，移除了 Swin 相关的参数，增加了 Restormer 相关的参数
    def __init__(self, in_chans_vis=3,
                 in_chans_ir=1, out_chans=3, patch_size=4,
                 embed_dims=[24, 48],  # 简化后的维度
                 mlp_ratios=[2.],     # 映射到 ffn_expansion_factor
                 depths=[1],          # 映射到 BasicLayer 的 depth
                 num_heads=[2],
                 # 新增参数，用于配置 Restormer Block
                 bias=False,
                 LayerNorm_type='WithBias'):
        super().__init__()

        self.patch_size = patch_size
        text_channels = 512

        self.patch_embed_vis = PatchEmbed(patch_size=1, in_chans=in_chans_vis, embed_dim=embed_dims[0], kernel_size=3)
        self.patch_embed_ir  = PatchEmbed(patch_size=1, in_chans=in_chans_ir,  embed_dim=embed_dims[0], kernel_size=3)



        # --- 修改后的 BasicLayer 实例化 ---
        # 传递新的、简化的参数给 BasicLayer
        self.layer1 = BasicLayer(
            dim=embed_dims[0],      #embed_dims = [24, 48]
            depth=depths[0],        #depths = [2]
            num_heads=num_heads[0], #num_heads = [2]
            ffn_expansion_factor=mlp_ratios[0],  # mlp_ratio 映射到这里 mlp_ratios = [2.0]
            bias=bias,
            LayerNorm_type=LayerNorm_type
        )

        # self.patch_merge1 = PatchEmbed(patch_size=2, in_chans=embed_dims[0], embed_dim=embed_dims[1])   #patch_size = 4,in_chans = 1,embed_dims = [24, 48]
        self.fuse_text_image = TextImageCrossAttention(embed_dims[0], text_channels);    #embed_dims = [24, 48],text_channels = 512

        self.patch_unembed1 = PatchUnEmbed(
            patch_size=1,
            out_chans=out_chans,      # 3
            embed_dim=embed_dims[0],
            kernel_size=3,
            text_dim=512
        )        
        self.ac = nn.Tanh()

    def check_image_size(self, x):
        _, _, h, w = x.size()
        mod_pad_h = (self.patch_size - h % self.patch_size) % self.patch_size
        mod_pad_w = (self.patch_size - w % self.patch_size) % self.patch_size
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
        return x

    # forward 方法无需修改，因为它只与 BasicLayer 的输入输出接口交互
    def forward(self, vis, ir, text_features, text_masks=None):

        # ===== 统一文本特征的尺度与 dtype（避免“训练/测试不一致”）=====
        assert text_features.shape[0] == vis.shape[0], \
            f"Batch mismatch: text_features batch={text_features.shape[0]}, vis batch={vis.shape[0]}"
        text_features = text_features.to(vis.dtype).to(vis.device)
        text_features = F.normalize(text_features, dim=-1)

        H, W = vis.shape[2:]        #H=512 W=640
        # vision = torch.cat([vis],1);        #torch.Size([1, 3, 512, 640])
        vis = self.check_image_size(vis)      #torch.Size([1, 3, 512, 640])

        # ass_vision = torch.cat([ir],1);     #torch.Size([1, 1, 512, 640])
        ir  = self.check_image_size(ir)      #torch.Size([1, 1, 512, 640])

        x_vis = self.patch_embed_vis(vis)      #torch.Size([1, 24, 512, 640])
        x_ir  = self.patch_embed_ir(ir)    #torch.Size([1, 24, 512, 640])
        # 调用修改后的 BasicLayer
        x_vis, x_ir = self.layer1(x_vis, x_ir)       #torch.Size([1, 24, 512, 640])
        
        # text_fused_features = self.fuse_text_image(x, ass_vision, text_features);       #torch.Size([1, 24, 512, 640])
        # ✅ 永远拿到 w/logit：就算不需要 attn，也用 return_attn=True 拿到辅助量
        want_attn = getattr(self, "return_attn", False)

        fused_feat, attn_vis, attn_ir, w, logit = self.fuse_text_image(
            x_vis, x_ir, text_features,
            text_masks=text_masks,
            return_attn=True            # ✅ 强制 True，保证 w/logit 不为 None
        )


        # 如果你不想保存/返回注意力图，就直接丢掉（但 w/logit 保留）
        if not want_attn:
            attn_vis, attn_ir = None, None
        
        # ===== 用 w 控制融合 文本只影响 alpha（权重），不直接进 decoder=====
        alpha = torch.sigmoid(logit)   # shape: [B, 1, H, W]

        fused = alpha * x_vis + (1 - alpha) * x_ir
        out = self.patch_unembed1(fused, text_features)
        
        out = self.ac(out)
        out = out / 2 + 0.5
        out = out[:, :, :H, :W]

        # ✅ 永远返回 5 个
        return out, attn_vis, attn_ir, w, logit



# --- 更新后的工厂函数 ---
# 移除了 Swin 相关的参数传递，并设置了 Restormer Block 的默认参数
def R2TFusionNet_t():
    return R2TFusionNet(
        in_chans_vis=3,
        in_chans_ir=1,
        out_chans=3,
        embed_dims=[24, 48],
        mlp_ratios=[2.0],
        depths=[2], # 增加深浅层特征提取
        num_heads=[2],#保留接口兼容旧调用，当前版本未使用 num_heads
        # 为 Restormer 的 TransformerBlock 提供参数
        bias=False,
        LayerNorm_type='WithBias'
    )


# Backward-compatible aliases for earlier internal scripts/checkpoints.
TextFusionNet = R2TFusionNet
TextFusionNet_t = R2TFusionNet_t
