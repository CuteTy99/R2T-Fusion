# R2T-Fusion

R2T-Fusion 的主要代码，仅包含训练、推理及其必要依赖。

## 数据集与划分

本文以**图像对**为基本单位，采用固定随机种子 `2026`，按照 `8:2` 的
比例将数据划分为训练集和验证集：

| 子集 | 图像对 | 每对文本数 | 图文样本 |
|---|---:|---:|---:|
| 训练集 | 1600 | 5 | 8000 |
| 验证集 | 400 | 5 | 2000 |

划分时，同一图像对对应的 5 条文本及其区域标注必须全部保留在同一子集，
不得拆分到训练集和验证集，以避免数据泄漏。

测试阶段采用官方提供的 **250 对 IVT-LLVIP 测试图像**，用于评价
R2T-Fusion 在相同数据分布下的融合性能。测试集不参与训练或验证划分。

推荐目录结构如下：

```text
data/
├── train/                         # 1600 对 / 8000 组图文样本
│   ├── ir/<image_id>.png
│   ├── vis/<image_id>.png
│   ├── text/<image_id>_<text_index>.txt
│   └── association/
│       └── IVT_LLVIP_2000_imageIndex_<image_id>_textIndex_<text_index>/
│           └── Final_Finetuned_BinaryInterestedMap.png
├── val/                           # 400 对 / 2000 组图文样本
│   ├── ir/
│   ├── vis/
│   ├── text/
│   └── association/
└── test/                          # 官方 250 对 IVT-LLVIP 测试图像
    ├── ir/
    ├── vis/
    └── text/                      # 如测试协议提供文本条件，则按同一命名放置
```

`train.py` 的 `--data-root` 应指向 `data/train`；`infer.py` 的
`--data_root` 可指向验证集或官方测试集。当前代码不在运行时重新划分数据，
因此请先按固定随机种子 2026 生成上述训练/验证目录。训练入口会直接发现
划分后保留的图像编号，并检查 1600 对图像各自对应的 5 条文本和区域标注，
不会把随机划分结果误当作连续的 `1..1600` 编号。

## 主要文件

```text
train.py                       R2T-Fusion 训练入口
infer.py                       R2T-Fusion 推理及基础指标入口
models/r2t_fusion.py           主模型
models/r2t_fusion_trm.py       TRM 推理变体
utils.py                       数据与图像工具
args_fusion.py                 默认训练参数
mask_annealing.py              GT 到预测 mask 的退火策略
third_party/clip/              必需的 CLIP 代码
requirements.txt              Python 依赖
```

## 使用

训练集默认包含 1600 个图像对：

```bash
python train.py \
  --data-root /path/to/data/train \
  --output-root runs \
  --seed 2026 \
  --train-number 1600
```

在验证集或官方 IVT-LLVIP 测试集上推理：

```bash
python infer.py \
  --data_root /path/to/data/test \
  --ckpt /path/to/R2T_Fusion_last.model \
  --out_dir outputs
```

本目录不包含数据集、模型权重、实验输出、论文画图脚本和对比方法仓库。
R2T-Fusion 基于公开 TextFusion 代码进行开发；必要的 CLIP 和 Restormer
许可证保留在 `third_party/licenses/` 中。
