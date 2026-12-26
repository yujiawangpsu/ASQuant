"""
ASQuant: Adaptive Quantization Range Learning
—— 轻量网 + CIFAR-100 版（mobilenet_v2 / mnasnet1_0 / regnet_x_800mf /
   regnet_x_3_2gf / resnet20_cifar100）

定稿 Top-1（零 env 直出, W4A4）:
    ImageNet-1K val（torchvision 官方 FP32 预训练权重）:
        MobileNetV2      58.66   (FP32 71.88; β_w=1.0, hybrid + 深层 sym 逐通道 z_max)
        MnasNet1.0       58.90   (FP32 73.46; β_w=1.0 + β_z=0.75, hybrid + 深层 sym
                                   逐通道 z_max + 偏置校正 + MAXC=256)
        RegNetX-800MF    73.08   (FP32 75.21)
        RegNetX-3.2GF    76.95   (FP32 78.36)
    CIFAR-100 test（自训 FP32 ckpt, ASQ_CKPT 指定）:
        ResNet-20        66.97   (FP32 68.53; β_z=0.75)

逐架构烘焙默认（ASQ_MODEL 解析后经 os.environ.setdefault 注入, 显式 env 优先）:
    mobilenet_v2       ASQ_SIGNED_AFFINE=2 + ASQ_DEEP_SYM_PC=1 + ASQ_W_BETA=1.0
    mnasnet1_0         ASQ_SIGNED_AFFINE=2 + ASQ_DEEP_SYM_PC=1 + ASQ_BIAS_CORR=1
                       + ASQ_ACT_PMAX_MAXC=256 + ASQ_W_BETA=1.0 + ASQ_BETA_Z=0.75
    resnet20_cifar100  ASQ_BETA_Z=0.75（β_z per-dataset 定案: ImageNet 0.5 / CIFAR 0.75）
    regnet_x_800mf / regnet_x_3_2gf   无附加（全局默认即定稿）

配置:
    · 主线卷积: 4-bit 权重（per-channel 对称, α_w≡1 MinMax 裁剪 + β_w 幂映射
      冻结, 分块联合优化, 退火 AdaRound 取整精化）+ 4-bit 激活（per-channel
      α_z 与 per-channel z_max, 输入通道数 ≤MAXC 的层启用, 激活幂映射 β_z
      固定, Step 4 逐 conv α_z 精化）
    · signed 输入 conv 零点非对称混合档（SIGNED_AFFINE=2: C≤MAXC 层 affine,
      深层回对称 + 逐通道 z_max）—— mobilenet_v2 / mnasnet1_0 定稿组件
    · 敏感层 8-bit: stem 首 conv（权重 AdaRound, per-channel scale, 输入
      zero-point 非对称）/ fc·classifier（per-tensor RTN）
    · downsample·proj: 4-bit 主线化（DS_MAIN）+ 两阶段块重建（DS_PASS2）
    · L1IN8: 首单元首 conv（+RegNet 首块 proj conv）输入激活 8-bit
    · 残差连接: 恒等支路不重复量化; blockwise 重建以「当前块 FP 输出」为参考、
      上游已量化; 重建单元 = RegNet ResBottleneckBlock / MV2·MnasNet
      InvertedResidual, 块外主线 conv 作 singleton 单元, 顺序由前向钩子探测

用法:
    python -u asquant_light.py            # 默认 mobilenet_v2, 数据 ./imagenet
    ASQ_MODEL=regnet_x_3_2gf ASQ_DATA=/path/to/imagenet python -u asquant_light.py

CIFAR-100 用法（ResNet-20, 需自训 FP32 ckpt, FP32=68.53 自检）:
    ASQ_MODEL=resnet20_cifar100 ASQ_DATA=/path/to/cifar100 \
        ASQ_CKPT=/path/to/resnet20_cifar100_fp32.pth python -u asquant_light.py
    口径: 校准 = train 集 seed=42 抽 1024（ToTensor+Normalize 无增广）, 评测 = test 集

环境变量（全部可选, 默认 = 定稿值）:
    ASQ_MODEL            mobilenet_v2 / mnasnet1_0 / regnet_x_800mf /
                         regnet_x_3_2gf / resnet20_cifar100   (默认 mobilenet_v2)
    ASQ_DATA             ImageNet 根目录 / [cifar] 含 cifar-100-python 的目录
                                                                  (默认 ./imagenet)
    ASQ_CKPT             [resnet20_cifar100] FP32 ckpt 路径
                                       (默认 ./resnet20_cifar100_fp32.pth)
    ASQ_CIFAR_CALIB_AUG  1 = CIFAR 校准集加 RandomCrop+HFlip       (默认 0)
    ASQ_CALIB            校准样本数                                 (默认 1024)
    ASQ_BLOCK_CALIB      blockwise 重建用子集样本数                 (默认 512)
    ASQ_PHASE1_STEPS     阶段1联合优化步数（α_w+β_w+α_z）           (默认 100)
    ASQ_AR_STEPS         阶段2退火 AdaRound 步数                   (默认 500)
    ASQ_AR_DECAY         退火温度底数（0.945^t, 地板 0.01）         (默认 0.945)
    ASQ_AR_LR            AdaRound V 学习率                          (默认 1e-2)
    ASQ_AR_LAMBDA        AdaRound 正则系数（0 = 纯 MSE）            (默认 0.0)
    ASQ_SAR_STEPS        conv1/downsample 权重 AdaRound 步数        (默认 300)
    ASQ_SAR_BATCH        conv1/downsample AdaRound 校准子集样本数    (默认 128)
    ASQ_BETA_Z           固定激活幂映射指数（1.0 = 线性映射）
                         (默认 0.5; mnasnet1_0 / resnet20_cifar100 烘焙 0.75)
    ASQ_W_BETA           权重幂映射 β_w（1.0 = 线性）
                         (默认 0.5; mobilenet_v2 / mnasnet1_0 烘焙 1.0)
    ASQ_W_BETA_FREEZE    1 = β_w 冻结; 0 = Adam 精化                (默认 1)
    ASQ_FIX_AW           1 = α_w≡1 MinMax 裁剪                      (默认 1)
    ASQ_FIX_AZ           1 = α_z≡1 MinMax 量程（消融地板档）         (默认 0)
    ASQ_DW_AW_FREE       1 = depthwise conv 解冻 α_w（消融档）       (默认 0)
    ASQ_DS_MAIN          1 = downsample/proj 4-bit 主线化            (默认 1)
    ASQ_DS_PASS2         1 = 两阶段块重建（需 DS_MAIN=1）            (默认 1)
    ASQ_DS_BIT           downsample 位宽（仅 DS_MAIN=0 历史档）      (默认 4)
    ASQ_DS_WBIT / ASQ_DS_ABIT / ASQ_DS_ASYM   位宽分离 / 激活非对称（同上）
    ASQ_ACT_PMAX_MAXC    per-channel z_max 的输入通道数上限
                         (默认 128; mnasnet1_0 烘焙 256)
    ASQ_SIGNED_AFFINE    signed 输入 conv 激活: 0=对称 / 1=全 affine /
                         2=混合档（C≤MAXC affine, 深层对称+逐通道 z_max）
                         (默认 0; mobilenet_v2 / mnasnet1_0 烘焙 2)
    ASQ_DEEP_SYM_PC      1 = 混合档深层 sym conv 逐通道 z_max
                         (默认 0; mobilenet_v2 / mnasnet1_0 烘焙 1)
    ASQ_DEEP_SYM_PC_Q    逐通道分位数                               (默认 0.999)
    ASQ_BIAS_CORR        1 = 量化偏置校正（DFQ 式）
                         (默认 0; mnasnet1_0 烘焙 1)
    ASQ_L1IN_ABIT        首单元首 conv 输入激活位宽（0 = 关）        (默认 8)
    ASQ_CONV1_IN_ASYM    1 = stem conv 输入 zero-point 非对称        (默认 1)
    ASQ_ADAM_STEPS       Step 4 每 conv α_z 精化步数                (默认 80)
    ASQ_STEP4_CHUNK      Step 4 / GSS 批内分块（数学等价）           (默认 256)
    ASQ_SKIP_FP_EVAL     1 = 跳过 FP32 评估                         (默认 0)
    ASQ_VAL_BATCH        验证 batch size                            (默认 32)
    ASQ_VAL_MAX_BATCHES  验证最多 batch 数（0 = 全部）               (默认 0)

引用: 若本代码对你的研究有帮助, 请引用（占位, 发表后更新）:
    @software{asquant2026,
          title  = {ASQuant: Adaptive Quantization Range Learning},
          author = {Yujia Wang},
          year   = {2026},
          url    = {https://github.com/yujiawangpsu/ASQuant}
    }

License: MIT
依赖: torch >= 2.0, torchvision, numpy, tqdm（可选）。
"""

import copy
import math
import os
import random
from collections import defaultdict

# 默认开启 expandable_segments 防 Step 4 显存碎片 OOM (r101/r18 实测触发过)。
# 必须在任何 CUDA 初始化前设置; setdefault 保留用户显式覆盖权 (export 优先)。
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.models as models
import torchvision.transforms as transforms
from torch.optim import Adam
from torch.utils.data import DataLoader, Subset

try:
    from tqdm import tqdm
except ImportError:  # 无 tqdm 环境降级
    class _TqdmStub:
        def __init__(self, iterable=None, **kwargs):
            self._iterable = iterable
        def __iter__(self):
            return iter(self._iterable)
        def __next__(self):
            raise StopIteration
        def close(self):
            pass
        def update(self, n=1):
            pass
        def set_postfix(self, *args, **kwargs):
            pass
        def set_description(self, *args, **kwargs):
            pass
    def tqdm(x=None, **kwargs):
        return _TqdmStub(x, **kwargs)


# ===================== 全局随机种子 =====================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(42)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _env(key, default):
    v = os.getenv(key)
    if v is None:
        return default
    if isinstance(default, bool):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return type(default)(v)


# ===================== 超参数配置（默认 = 定稿值，环境变量可覆盖）====================
CALIB_SAMPLE_NUM = _env("ASQ_CALIB", 1024)           # 校准样本总数
BLOCKWISE_CALIB_NUM = _env("ASQ_BLOCK_CALIB", 512)   # blockwise 重建用子集样本数（已验证最优）
DATA_ROOT = _env("ASQ_DATA", "./imagenet")
# [CIFAR-100 扩展] resnet20_cifar100 共用 FP32 ckpt 路径（仅该模型使用）
CKPT_PATH = _env("ASQ_CKPT", "./resnet20_cifar100_fp32.pth")
# 1 = 校准集加 RandomCrop(32,pad4)+HFlip（对齐 ImageNet 入口的增广校准口径;
# seed=42 下仍全流程确定）; 0 = ToTensor+Normalize（默认, 与 66.25 基线逐位一致）
CIFAR_CALIB_AUG = _env("ASQ_CIFAR_CALIB_AUG", 0)

# ---- 阶段 1/2: 分块联合优化 + 退火 AdaRound ----
PHASE1_STEPS = _env("ASQ_PHASE1_STEPS", 100)   # 阶段 1: α_w+β_w+α_z 联合 Adam 步数
AR_STEPS = _env("ASQ_AR_STEPS", 500)           # 阶段 2: AdaRound V 退火优化步数
AR_DECAY = _env("ASQ_AR_DECAY", 0.945)         # 退火温度底数: T = max(0.945^t, 0.01)
AR_LR = _env("ASQ_AR_LR", 1e-2)                # AdaRound V 学习率
AR_LAMBDA = _env("ASQ_AR_LAMBDA", 0.0)         # AdaRound 正则系数（0 = 纯 MSE 目标）

# ---- 敏感层 8-bit 权重 AdaRound (conv1 per-channel / downsample per-tensor) ----
SAR_STEPS = _env("ASQ_SAR_STEPS", 300)         # conv1/downsample V 退火步数
SAR_BATCH = _env("ASQ_SAR_BATCH", 128)         # 校准子集样本数
SAR_LR = 1e-3                                  # 学习率
# ---- 激活幂映射 ----
BETA_Z = _env("ASQ_BETA_Z", 0.5)               # L1–L4 全层激活幂映射指数（u=(z/clip)^β_z；1.0=线性映射）

# ---- [EXP-V9] α/β 组合消融旋钮（2026-10-20）----
# 权重侧 GSS 搜索与 Phase 1 精化的 β_w 初值；1.0=线性权重映射
W_BETA = _env("ASQ_W_BETA", 0.5)
assert 0.0 < W_BETA <= 1.0, f"ASQ_W_BETA 需在 (0,1], 收到 {W_BETA}"
# 1=β_w 冻结在 ASQ_W_BETA（不进 Phase 1 Adam; 组合消融的干净语义）; 0=Adam 精化（=v9 行为）
W_BETA_FREEZE = _env("ASQ_W_BETA_FREEZE", 1)   # v10 定稿=1（β_w 冻结; 0=v9 行为 Adam 精化）
# 1=α_w ≡ 1.0（MinMax 裁剪, 跳过权重 GSS, α_w 不进 Adam; β_w 仍按上两旋钮生效）
FIX_AW = _env("ASQ_FIX_AW", 1)                   # v10 定稿=1（α_w≡1 MinMax; EXP-V9 消融: GSS+Adam 裁剪为负贡献）
# 1=α_z ≡ 1.0（MinMax 量程, 跳过激活 GSS/Adam/Step4 的 α_z 精化; β_z 仍生效）
FIX_AZ = _env("ASQ_FIX_AZ", 0)
# [EXP-IR4] E-G: 1=depthwise conv（groups>1 且 weight (C,1,K,K)）在 FIX_AW=1
# 下解冻 α_w（GSS 初值 + Phase1 Adam）; 0=全局遵守 FIX_AW（默认, 零回归）
DW_AW_FREE = _env("ASQ_DW_AW_FREE", 0)
assert DW_AW_FREE in (0, 1), f"ASQ_DW_AW_FREE 只支持 0/1, 收到 {DW_AW_FREE}"
assert not FIX_AW or W_BETA_FREEZE, \
    "ASQ_FIX_AW=1 时 α_w 不动、β_w 进 Adam 无意义, 请配 ASQ_W_BETA_FREEZE=1"
# ---- per-channel z_max (ActPMax): 输入通道数 ≤ MAXC 的层启用, 分位数 q=0.999 ----
ACT_PMAX_MINC = 0                              # 通道数下限（0 = 不限）
ACT_PMAX_MAXC = _env("ASQ_ACT_PMAX_MAXC", 128) # 通道数上限（收益在浅层小 C 层; 深层重尾离群是净伤害）

# ---- 运行控制 ----
SKIP_FP_EVAL = _env("ASQ_SKIP_FP_EVAL", False)
VAL_BATCH = _env("ASQ_VAL_BATCH", 32)
VAL_MAX_BATCHES = _env("ASQ_VAL_MAX_BATCHES", 0)

GOLDEN_MAX_ITER = 30                           # 黄金分割搜索最大迭代
GOLDEN_TOL = 1e-5                              # 收敛容差

ADAM_STEPS = _env("ASQ_ADAM_STEPS", 80)        # Step 4 每 conv α_z 精化步数
STEP4_CHUNK = _env("ASQ_STEP4_CHUNK", 256)     # Step 4 / GSS 批内分块（防轻量网大特征图 OOM；数学等价）
# ---- [EXP-IR1] 有符号输入 conv 的零点非对称（affine）激活量化（2026-11-13）----
# 动机: 倒置残差网（MV2/MnasNet）的 expand/尾部 conv 输入来自线性 pw/BN 输出，
# 实测逐通道 |mean|/std 中位 ~1.0-1.3（BN 融合后通道偏置 + 残差流 DC 漂移），
# 对称量化强制零中心浪费至多一半量程（合成数据实测: |mu|/sd=1.0 时 affine 较对称
# 4-bit 激活 MSE 降 ~43%）。1=signed 层改 affine（[lo,hi] 双端 α 收缩 + 16 级,
# β_z 强制 1.0——幂映射在移位后的单侧 u 上会错误加密量程低端）; 0=对称（v10.1 修复档）。
# 与 conv1 输入 CONV1_IN_ASYM 同一口径推广到全部 signed 主线 conv。
SIGNED_AFFINE = _env("ASQ_SIGNED_AFFINE", 0)   # 0=对称档（默认, 与 48.82/50.94 逐位一致）
assert SIGNED_AFFINE in (0, 1, 2), f"ASQ_SIGNED_AFFINE 只支持 0/1/2, 收到 {SIGNED_AFFINE}"
DEEP_SYM_PC = _env("ASQ_DEEP_SYM_PC", 0)       # [EXP-IR2] 混合档深层 sym 逐通道 z_max
assert DEEP_SYM_PC in (0, 1), f"ASQ_DEEP_SYM_PC 只支持 0/1, 收到 {DEEP_SYM_PC}"
DEEP_SYM_PC_Q = _env("ASQ_DEEP_SYM_PC_Q", 0.999)   # [EXP-IR2b] 逐通道分位数
assert 0.9 < DEEP_SYM_PC_Q < 1.0, f"ASQ_DEEP_SYM_PC_Q 需在 (0.9, 1), 收到 {DEEP_SYM_PC_Q}"
BIAS_CORR = _env("ASQ_BIAS_CORR", 0)           # [EXP-IR3] 量化偏置校正(DFQ 式)
assert BIAS_CORR in (0, 1), f"ASQ_BIAS_CORR 只支持 0/1, 收到 {BIAS_CORR}"
ADAM_LR = 1e-3

BIT_MAIN = 4                                   # 主线卷积权重/激活位宽
BIT_SENSITIVE = 8                              # conv1 / fc 位宽（downsample 由 DS_BIT 控制）

# ---- downsample 位宽（仅 ASQ_DS_MAIN=0 历史档生效）----
# downsample 短接卷积用 DS_BIT 替代 8-bit 敏感层待遇，量化方式不变
# （SimpleAR 线性 Min-Max 网格 + 退火 AdaRound + 层内激活同位宽），仅降位宽。
DS_BIT = _env("ASQ_DS_BIT", 4)                 # downsample 权重/激活位宽（4=探测档, 8=定稿档）
assert DS_BIT in (4, 8), f"ASQ_DS_BIT 仅支持 4/8, 收到 {DS_BIT}"
# 权重/激活位宽分离 + 激活非对称探测（定位 4-bit 崩溃来源）：
#   ASQ_DS_WBIT/ASQ_DS_ABIT 缺省 = DS_BIT；ASQ_DS_ASYM=1 激活去符号位（非负输入用满量程）
DS_WBIT = _env("ASQ_DS_WBIT", DS_BIT)
DS_ABIT = _env("ASQ_DS_ABIT", DS_BIT)
DS_ASYM = _env("ASQ_DS_ASYM", 0)
for _b in (DS_WBIT, DS_ABIT):
    assert _b in (4, 8), f"ASQ_DS_WBIT/ABIT 仅支持 4/8, 收到 {_b}"

# ds 主线化（BRECQ 式「块级吸收」探测, 2026-10-17）：1 = downsample 改用主线
# QuantizedConv2d（W4A4, per-channel α_w/β_w 幂映射 + 退火 AdaRound），blockwise_calibrate
# 按 isinstance(QuantizedConv2d) 收集块内卷积, ds 自动进入 Phase 1 联合优化与 Step 4,
# 误差由块级重建吸收（对齐 BRECQ 的短接处理方式）。此档位下 DS_* 位宽/粒度/对称旋钮忽略。
DS_MAIN = _env("ASQ_DS_MAIN", 1)                 # v10 定稿=1（ds 4-bit 主线化块级吸收; 0=ds Simple 档历史复现）
# 两阶段块重建（需 DS_MAIN=1）：Pass A 先重建主路（ds FP 直通），Pass B ds 独享
# 全部 Phase 1/AR 步数做块级吸收。动机：联合模式 ds 与主路共享固定步数预算,
# 诊断存在容量竞争（DS_MAIN 较 v8 的 -0.49 均值差距深网侧尤甚）。
DS_PASS2 = _env("ASQ_DS_PASS2", 1)               # v10 定稿=1（两阶段块重建）
assert not DS_PASS2 or DS_MAIN, "ASQ_DS_PASS2=1 需要 ASQ_DS_MAIN=1"

# conv1 输出 8-bit（v9 定稿组件）: 0=关(历史探测档); 8=layer1.0.conv1（及 DS_MAIN 下
# layer1.0 投影 ds）的输入激活 8-bit, 即 conv1 输出（maxpool 后）保持 8-bit 精度进入
# layer1——BRECQ 相对 QDrop 的额外 8-bit 敏感位（首层输入 / conv1 输出 / fc 输出）。
# 单因子四网 +0.49/+0.11/+0.71/+0.86（均值 72.42→72.96）, 2026-10-19 采纳。
L1IN_ABIT = _env("ASQ_L1IN_ABIT", 8)
assert L1IN_ABIT in (0, 8), f"ASQ_L1IN_ABIT 只支持 0(关) 或 8, 收到 {L1IN_ABIT}"
# conv1 输入 zero-point 真非对称（v9 定稿组件）: 0=关(对称 8-bit); 1=scale=(max−min)/255
# + zp=round(−min/scale), 有符号归一化输入映射满 256 格。
# 注意：网络输入是 normalize 后的有符号 tensor——非负 clamp 式 asym 会把负值清零
# （2026-10-19 r50 45.85% 崩塌根因，首轮 asym 实现即此错误，已改为 in_affine）。
# 叠加 L1IN8 四网 −0.02/−0.13/+0.15/0.00 均值零差（r34 按噪声带规则属破带留档，
# v9 采纳系用户定案：3/4 单项最优 + BRECQ 输入口径完全对齐）, 2026-10-19 采纳。
CONV1_IN_ASYM = _env("ASQ_CONV1_IN_ASYM", 1)
assert CONV1_IN_ASYM in (0, 1), f"ASQ_CONV1_IN_ASYM 只支持 0(关) 或 1(开), 收到 {CONV1_IN_ASYM}"

QUANT_DESC = (f"W4A4 + ActPC + ActPMax(C<=128) + ActPow(beta_z={BETA_Z}) "
              f"+ TempAnnealAdaRound + Sensitive8(conv1/fc) "
              + (f"+ DS主线化({'两阶段' if DS_PASS2 else '联合'},块级吸收) " if DS_MAIN else
                 f"+ DS W{DS_WBIT}A{DS_ABIT}{'asym' if DS_ASYM else ''}-AR ")
              + (f"+ conv1输出A{L1IN_ABIT}bit " if L1IN_ABIT else "")
              + (f"+ conv1输入zp-asym " if CONV1_IN_ASYM else "")
              + (f"[V10: Wβ={W_BETA}{'冻' if W_BETA_FREEZE else 'Adam'}"
                 f"{' α_w=1' if FIX_AW else ''}{' α_z=1' if FIX_AZ else ''}] ")
              + f"+ Step4_alpha_z [V10 定线]")


# ===================== BN 融合 =====================
def fuse_conv_bn(conv, bn):
    assert isinstance(conv, nn.Conv2d)
    assert isinstance(bn, nn.BatchNorm2d)
    assert conv.out_channels == bn.num_features

    bn.eval()
    device = conv.weight.device

    with torch.no_grad():
        mean = bn.running_mean
        var = bn.running_var
        gamma = bn.weight
        beta = bn.bias
        eps = bn.eps

        std = torch.sqrt(var + eps)
        scale = gamma / std

        w_fused = conv.weight * scale.view(-1, 1, 1, 1)

        if conv.bias is not None:
            b_fused = (conv.bias - mean) * scale + beta
        else:
            b_fused = beta - mean * scale

        fused_conv = nn.Conv2d(
            in_channels=conv.in_channels,
            out_channels=conv.out_channels,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
            bias=True,
            padding_mode=conv.padding_mode,
        ).to(device)

        fused_conv.weight.data.copy_(w_fused)
        fused_conv.bias = nn.Parameter(b_fused.to(device))

    return fused_conv


def fuse_model_bn(model):
    def _fuse_module(module):
        for name, child in list(module.named_children()):
            _fuse_module(child)

        children = list(module.named_children())
        if len(children) < 2:
            return

        names = [n for n, _ in children]
        mods = [m for _, m in children]

        i = 0
        while i < len(mods) - 1:
            curr_name, curr_mod = names[i], mods[i]
            next_name, next_mod = names[i + 1], mods[i + 1]

            if isinstance(curr_mod, nn.Conv2d) and isinstance(next_mod, nn.BatchNorm2d):
                fused_conv = fuse_conv_bn(curr_mod, next_mod)
                setattr(module, curr_name, fused_conv)
                setattr(module, next_name, nn.Identity())
                i += 2
            else:
                i += 1

    model.eval()
    _fuse_module(model)
    return model


# ===================== Per-Channel 权重量化器（α+β 幂映射网格，可选 AdaRound 取整）====================
class WeightQuantizer(nn.Module):
    """对称 per-output-channel 权重量化。

    量化网格: clip_c = α_c · max|w_c|,  u = |w|/clip,  u' = u^β,
              q = round(u'·q_max) ∈ [0, 2^(bit-1)-1],  w_deq = sign(w)·(q/q_max)^(1/β)·clip
    AdaRound: q = floor(u'·q_max) + h,  h = clamp(σ(V/T)(ζ-γ)+γ, 0, 1),  ζ=1.1, γ=-0.1
    """

    def __init__(self, bit=8):
        super().__init__()
        self.bit = bit
        self.q_max = (1 << (bit - 1)) - 1
        self.eps = 1e-8
        self.zeta = 1.1
        self.gamma = -0.1

    def forward(self, w, alpha, beta, w_max_per_chan, V=None, temperature=1.0):
        if not torch.is_tensor(alpha):
            alpha = torch.tensor(alpha, device=w.device, dtype=w.dtype)
        if not torch.is_tensor(beta):
            beta = torch.tensor(beta, device=w.device, dtype=w.dtype)
        if not torch.is_tensor(w_max_per_chan):
            w_max_per_chan = torch.tensor(w_max_per_chan, device=w.device, dtype=w.dtype)

        alpha = alpha.view(-1, *([1] * (w.dim() - 1)))
        beta = beta.view(-1, *([1] * (w.dim() - 1)))
        w_max_per_chan = w_max_per_chan.view(-1, *([1] * (w.dim() - 1)))

        clip_threshold = alpha * w_max_per_chan + self.eps
        u = torch.abs(w) / clip_threshold
        u = torch.clamp(u, 0.0, 1.0)
        u_prime = u ** beta

        if V is not None:
            u_scaled = u_prime * self.q_max
            u_floor = torch.floor(u_scaled)
            h = torch.clamp(
                torch.sigmoid(V / temperature) * (self.zeta - self.gamma) + self.gamma,
                0.0, 1.0
            )
            u_q = u_floor + h
            u_q = torch.clamp(u_q, 0.0, float(self.q_max))
        else:
            u_q = torch.round(u_prime * self.q_max)
            u_q = torch.clamp(u_q, 0.0, float(self.q_max))

        u_deq = (u_q / self.q_max) ** (1.0 / (beta + self.eps))
        w_deq = torch.sign(w) * u_deq * clip_threshold

        return w_deq, u_q


# ===================== 激活量化器（per-tensor / per-channel α_z，幂映射 β_z）====================
class ActQuantizer(nn.Module):
    """ReLU 后非负激活的非对称量化: clip = α_z·z_max,  u = z/clip,  u' = u^β_z,
    q = round(u'·q_max) ∈ [0, 2^bit-1],  z_deq = (q/q_max)^(1/β_z)·clip。
    β_z = 1 退化为线性 Min-Max；β_z < 1 在小值区加密网格（非均匀量化）。
    α_z / z_max 为 (C,) 张量时按通道 broadcast（per-channel 路径）。
    """

    def __init__(self, bit=8, symmetric=False, beta_z=1.0, affine=False):
        super().__init__()
        self.bit = bit
        self.symmetric = symmetric
        self.affine = affine
        self.beta_z = float(beta_z)
        if affine:
            # 零点非对称（有符号输入专用）: z_max 存双端量程 R=hi−lo, z_lo 存低端,
            # clip 区间 [lo+(1−α)R/2, hi−(1−α)R/2]（α 双端对称收缩）, 16 级线性网格。
            # β_z 强制 1.0: 移位后的 u∈[0,1] 是单侧坐标, 幂映射会错误加密量程低端。
            assert not symmetric and float(beta_z) == 1.0, \
                "affine 模式要求 symmetric=False 且 beta_z=1.0"
        self.q_max = (1 << (bit - 1)) - 1 if symmetric else (1 << bit) - 1
        self.eps = 1e-8

    def forward(self, z, alpha_z, z_max, z_lo=None):
        # per-channel: (C,) broadcast 到 (1,C,1,..)；标量/0-dim 走原路径
        if torch.is_tensor(alpha_z) and alpha_z.dim() == 1 and z.dim() >= 2:
            alpha_z = alpha_z.view(1, -1, *([1] * (z.dim() - 2)))
        if torch.is_tensor(z_max) and z_max.dim() == 1 and z.dim() >= 2:
            z_max = z_max.view(1, -1, *([1] * (z.dim() - 2)))
        if torch.is_tensor(z_lo) and z_lo.dim() == 1 and z.dim() >= 2:
            z_lo = z_lo.view(1, -1, *([1] * (z.dim() - 2)))
        clip_threshold = alpha_z * z_max + self.eps
        inv_beta = 1.0 / (self.beta_z + self.eps)

        if self.affine:
            assert z_lo is not None, "affine 量化需要 z_lo"
            lo = z_lo + (1.0 - alpha_z) * z_max * 0.5   # 双端向量程中心收缩
            u = (z - lo) / clip_threshold
            u = torch.clamp(u, 0.0, 1.0)
            z_q = torch.round(u * self.q_max)
            z_q = torch.clamp(z_q, 0.0, float(self.q_max))
            z_deq = z_q / self.q_max * clip_threshold + lo
        elif self.symmetric:
            sign_z = torch.sign(z)
            u = torch.abs(z) / clip_threshold
            u = torch.clamp(u, 0.0, 1.0)
            if self.beta_z != 1.0:
                # clamp(min=eps) 不可省: z=0（ReLU 输出大量精确零）处 pow(β<1) 反传 =
                # 0·inf = NaN, 会毒化 Adam。前向无影响: u<1e-6 时 z_q 本就为 0
                u = u.clamp(min=1e-6).pow(self.beta_z)
            z_q = torch.round(u * self.q_max)
            z_q = torch.clamp(z_q, 0.0, float(self.q_max))
            z_deq = z_q / self.q_max
            if self.beta_z != 1.0:
                z_deq = z_deq.pow(inv_beta)
            z_deq = sign_z * z_deq * clip_threshold
        else:
            # 非对称: 假设 z >= 0（ReLU 后激活）
            u = z / clip_threshold
            u = torch.clamp(u, 0.0, 1.0)
            if self.beta_z != 1.0:
                u = u.clamp(min=1e-6).pow(self.beta_z)   # 防 0·inf=NaN（同上）
            z_q = torch.round(u * self.q_max)
            z_q = torch.clamp(z_q, 0.0, float(self.q_max))
            z_deq = z_q / self.q_max
            if self.beta_z != 1.0:
                z_deq = z_deq.pow(inv_beta)
            z_deq = z_deq * clip_threshold

        return z_deq


# ===================== 权重 α 初值: 逐通道黄金分割搜索 =====================
def golden_section_search_per_channel(w, bit, w_max_per_chan, beta=0.5,
                                      tol=GOLDEN_TOL, max_iter=GOLDEN_MAX_ITER):
    """对每个输出通道在 α∈[0, 0.999] 内搜索使权重量化 MSE 最小的裁剪比初值。

    注: loss 值跟踪沿用 KQuant 原版写法（mask=True 分支 fc 吃到过期值, 部分通道
    搜索停滞）。已验证的更正值会使 α 初值偏移、需四网重验证, 为精确复现报告结果
    此处保留原版行为。"""
    gr = (math.sqrt(5) - 1) / 2
    num_channels = w_max_per_chan.shape[0]
    device = w.device
    dtype = w.dtype

    a = torch.zeros(num_channels, device=device, dtype=dtype)
    b = torch.full((num_channels,), 0.999, device=device, dtype=dtype)
    c = b - gr * (b - a)
    d = a + gr * (b - a)

    quant = WeightQuantizer(bit=bit)

    def loss_func(alpha_vec):
        with torch.no_grad():
            w_deq, _ = quant(w, alpha_vec, beta, w_max_per_chan)
        if w.dim() == 4:
            diff = (w_deq - w).pow(2).view(num_channels, -1).mean(dim=1)
        else:
            diff = (w_deq - w).pow(2).mean(dim=1)
        return diff

    fc = loss_func(c)
    fd = loss_func(d)

    for _ in range(max_iter):
        mask_c_smaller = fc < fd
        b = torch.where(mask_c_smaller, d, b)
        a = torch.where(~mask_c_smaller, c, a)
        old_c, old_d = c.clone(), d.clone()
        old_fc, old_fd = fc.clone(), fd.clone()
        c = b - gr * (b - a)
        d = a + gr * (b - a)
        fc_new = loss_func(c)
        fd_new = loss_func(d)
        # 原版跟踪写法（见函数 docstring 注）:
        fc = torch.where(mask_c_smaller, old_fc, fc_new)
        fd = torch.where(mask_c_smaller, fd_new, old_fd)
        if (b - a).max().item() < tol:
            break

    return (a + b) / 2


# ===================== 激活 α_z 初值: 黄金分割搜索（标量 / 逐通道）====================
def golden_section_search_act(z, bit, z_max, beta=1.0,
                              tol=GOLDEN_TOL, max_iter=GOLDEN_MAX_ITER,
                              beta_z=1.0, symmetric=False, z_lo=None):
    """α_z 初值搜索。z 为 conv 输入 (N,C,H,W) 时逐通道向量化, 返回 (C,) 张量;
    否则走标量路径, 返回 python float。beta_z 与模块量化器一致（幂映射参与目标）。
    z_lo 非 None 时走 affine 模式（z_max=双端量程 R, α 双端收缩）。"""
    if z.dim() == 4:
        return _golden_section_search_act_pc(z, bit, z_max, tol=tol, max_iter=max_iter,
                                             beta_z=beta_z, symmetric=symmetric, z_lo=z_lo)
    return _golden_section_search_act_scalar(z, bit, z_max, tol=tol, max_iter=max_iter,
                                             beta_z=beta_z, symmetric=symmetric, z_lo=z_lo)


def _golden_section_search_act_scalar(z, bit, z_max,
                                      tol=GOLDEN_TOL, max_iter=GOLDEN_MAX_ITER,
                                      beta_z=1.0, symmetric=False, z_lo=None):
    gr = (math.sqrt(5) - 1) / 2
    a, b = 0.0, 0.999
    c = b - gr * (b - a)
    d = a + gr * (b - a)

    quant = ActQuantizer(bit=bit, symmetric=symmetric, beta_z=beta_z,
                         affine=z_lo is not None)

    def loss(alpha):
        alpha_t = torch.tensor(alpha, device=z.device, dtype=z.dtype)
        with torch.no_grad():
            z_deq = quant(z, alpha_t, z_max, z_lo)
        return (z_deq - z).pow(2).mean().item()

    fc, fd = loss(c), loss(d)

    for _ in range(max_iter):
        if fc < fd:
            b = d
            d = c
            fd = fc
            c = b - gr * (b - a)
            fc = loss(c)
        else:
            a = c
            c = d
            fc = fd
            d = a + gr * (b - a)
            fd = loss(d)
        if abs(b - a) < tol:
            break

    return (a + b) / 2


def _golden_section_search_act_pc(z, bit, z_max,
                                  tol=GOLDEN_TOL, max_iter=GOLDEN_MAX_ITER,
                                  beta_z=1.0, symmetric=False, z_lo=None):
    """逐通道向量化金式搜索: 对 z (N,C,H,W) 的每个 channel 独立搜索 α_z。
    返回 (C,) 张量（z.device, z.dtype）。loss 值跟踪为修正版（fc=fc_new/fd=old_fd）。
    z_lo 非 None 时走 affine 模式（逐通道双端量程收缩）。"""
    gr = (math.sqrt(5) - 1) / 2
    num_channels = z.shape[1]
    device, dtype = z.device, z.dtype

    a = torch.zeros(num_channels, device=device, dtype=dtype)
    b = torch.full((num_channels,), 0.999, device=device, dtype=dtype)
    c = b - gr * (b - a)
    d = a + gr * (b - a)

    quant = ActQuantizer(bit=bit, symmetric=symmetric, beta_z=beta_z,
                         affine=z_lo is not None)
    n_total = z.shape[0]

    def loss_func(alpha_vec):
        with torch.no_grad():
            # 批内分块累计，避免整批（1024×C×H×W）中间张量爆显存；
            # 数学上与整批 mean(dim=(0,2,3)) 等价
            sse = None
            for _i in range(0, n_total, STEP4_CHUNK):
                z_c = z[_i:_i + STEP4_CHUNK]
                z_deq = quant(z_c, alpha_vec, z_max, z_lo)
                s = (z_deq - z_c).pow(2).sum(dim=(0, 2, 3))
                sse = s if sse is None else sse + s
        return sse / n_total

    fc = loss_func(c)
    fd = loss_func(d)

    for _ in range(max_iter):
        mask_c_smaller = fc < fd
        b = torch.where(mask_c_smaller, d, b)
        a = torch.where(~mask_c_smaller, c, a)
        old_c, old_d = c.clone(), d.clone()
        old_fc, old_fd = fc.clone(), fd.clone()
        c = b - gr * (b - a)
        d = a + gr * (b - a)
        fc_new = loss_func(c)
        fd_new = loss_func(d)
        # 修正 loss 值跟踪: mask=True 时 c' 是新点（fc=fc_new）、d'=old c（fd=old_fc）;
        # mask=False 时 c'=old d（fc=old_fd）、d' 是新点（fd=fd_new）。
        fc = torch.where(mask_c_smaller, fc_new, old_fd)
        fd = torch.where(mask_c_smaller, old_fc, fd_new)
        if (b - a).max().item() < tol:
            break

    return (a + b) / 2


# ===================== Step 4: Adam 精化 α_z =====================
def adam_optimize_alpha_z_act(layer, x, alpha_init, z_max, bit,
                              steps=ADAM_STEPS, lr=ADAM_LR, beta_z=1.0,
                              symmetric=False, z_lo=None):
    """以「量化输入 → 层输出」对 FP 输出的 MSE 为目标, Adam 精化 α_z。
    conv 输入时 α 为 (C,) per-output-channel 参数; 标量路径返回 0-dim 张量。
    z_lo 非 None 时走 affine 模式（z_max=量程 R, α 双端收缩）。"""
    device = x.device
    dtype = x.dtype

    if x.dim() == 4:
        num_channels = x.shape[1]
        if torch.is_tensor(alpha_init):
            alpha_init_t = alpha_init.detach().to(device=device, dtype=dtype).clone()
        else:
            alpha_init_t = torch.full((num_channels,), float(alpha_init),
                                      device=device, dtype=dtype)
        alpha = nn.Parameter(alpha_init_t, requires_grad=True)
    else:
        alpha = nn.Parameter(torch.tensor(alpha_init, device=device, dtype=dtype))
    quant = ActQuantizer(bit=bit, symmetric=symmetric, beta_z=beta_z,
                         affine=z_lo is not None)
    opt = Adam([alpha], lr=lr)

    n_total = x.shape[0]
    with torch.no_grad():
        # 分块算 FP 参考输出，避免整批一次前向（轻量网浅层 112×112 特征图）
        out_fp32 = torch.cat([layer(x[_i:_i + STEP4_CHUNK])
                              for _i in range(0, n_total, STEP4_CHUNK)], dim=0)

    for _ in range(steps):
        opt.zero_grad()
        # 批内分块 backward：梯度累加 = 整批 MSE(mean) 的梯度（按 n_c/N 加权，数学等价），
        # 每步只 step 一次，Adam 轨迹与整批版一致（仅浮点结合序差异）
        for _i in range(0, n_total, STEP4_CHUNK):
            x_c = x[_i:_i + STEP4_CHUNK]
            x_q = quant(x_c, alpha, z_max, z_lo)
            out_quant = layer(x_q)
            w_c = x_c.shape[0] / n_total
            (F.mse_loss(out_quant, out_fp32[_i:_i + x_c.shape[0]]) * w_c).backward()
        opt.step()
        alpha.data.clamp_(0.5, 0.999)

    return alpha.detach()


# ===================== 主线量化卷积层（S1/S2 由外部 blockwise_calibrate 驱动）====================
class QuantizedConv2d(nn.Module):
    """4-bit 主线卷积: per-channel 权重 (α_w, β_w 幂映射 + AdaRound 取整) +
    per-channel 激活 (α_z, β_z 幂映射)。capture 模式直通 FP。"""

    def __init__(self, origin_conv, bit=4, act_beta_z=1.0, abit=None):
        super().__init__()
        self.origin = origin_conv
        self.bit = bit

        self.w_quant = WeightQuantizer(bit)
        # abit: 激活位宽覆盖（默认跟随权重位宽）; ASQ_L1IN_ABIT=8 时
        # layer1.0.conv1 权重仍 4-bit、仅输入激活（conv1 输出）提至 8-bit
        self.act_quant = ActQuantizer(abit or bit, symmetric=False, beta_z=act_beta_z)   # 非对称

        self.w_max_per_chan = None
        self.alpha_w = None
        self.beta_w = None

        self.z_max = None
        self.alpha_z = 0.999
        # [EXP-IR3] BIAS_CORR 用: FP 原权重快照（BN 融合后、校准烘焙前）;
        # 仅 BIAS_CORR=1 时占用显存, 默认 None 零开销
        self.w_fp = origin_conv.weight.data.clone() if BIAS_CORR else None

        self._capture_mode = True

    def forward(self, x):
        has_param = isinstance(self.alpha_w, nn.Parameter) or \
                    (hasattr(self, 'V') and isinstance(self.V, nn.Parameter))

        if has_param:
            # 参数优化/部署路径: 同步激活量化
            if not self._capture_mode and self.z_max is not None:
                x = self.act_quant(x, self.alpha_z, self.z_max,
                                   getattr(self, 'z_lo', None))

            V = getattr(self, 'V', None)
            temp = getattr(self, 'adaround_temp', 1.0)
            w_deq, _ = self.w_quant(
                self.origin.weight, self.alpha_w, self.beta_w,
                self.w_max_per_chan, V=V, temperature=temp
            )
            return F.conv2d(
                x, w_deq, self.origin.bias,
                stride=self.origin.stride, padding=self.origin.padding,
                dilation=self.origin.dilation, groups=self.origin.groups
            )

        if self._capture_mode:
            return self.origin(x)

        if self.z_max is not None:
            x = self.act_quant(x, self.alpha_z, self.z_max,
                               getattr(self, 'z_lo', None))

        return self.origin(x)


def _aw_frozen(m):
    """[EXP-IR4] α_w 是否冻结: FIX_AW=0 全局解冻; FIX_AW=1 时默认冻结,
    DW_AW_FREE=1 仅对 depthwise conv（groups>1 且 weight (C,1,K,K)）解冻。
    MV2/MnasNet 的 dw 3×3 每通道仅 9 个权重, per-channel MinMax 量程被
    单根离群权重顶满 → 16 级网格浪费, 是轻量网 W4 权重侧经典痛点。"""
    if not FIX_AW:
        return False
    if not DW_AW_FREE:
        return True
    w = m.origin.weight
    return not (m.origin.groups > 1 and w.dim() == 4 and w.shape[1] == 1)


def blockwise_calibrate(basic_block, block_input, block_output_fp32, lr=ADAM_LR,
                        active=None):
    """分块重建: 对 block 内每个 QuantizedConv2d 依次
      S0   捕获 FP 输入, 激活 α_z 初值搜索
      S1   权重 α_w 逐通道 GSS 初值 (β_w = 0.5)
      阶段1  α_w + β_w + α_z 联合 Adam (输出 MSE 目标, 100 步)
      阶段2  固定 α/β/α_z, AdaRound V 指数退火优化 (T: 1 → 0.01, 500 步, 纯 MSE)
      烘焙   soft weight at T=0.01 写回 origin.weight
    参考输出 block_output_fp32 = 当前块 FP (capture) + 上游已量化输入。

    active: 可选 module id 集合（两阶段重建用）——只重建集合内卷积,
    集合外卷积保持调用前的 _capture_mode 不动（FP 直通或已烘焙量化）。"""
    quant_convs = []          # (sub_name, module) 对, name 供日志打印
    for sub_name, sub_m in basic_block.named_modules():
        if isinstance(sub_m, QuantizedConv2d):
            if active is None or id(sub_m) in active:
                quant_convs.append((sub_name, sub_m))

    if len(quant_convs) == 0:
        return

    for _, m in quant_convs:
        m._capture_mode = False

    # ============================================================
    # 预计算: 收集每个 QuantizedConv2d 的 FP32 输入, 搜索初始 α_z
    # ============================================================
    conv_inputs = {}
    def make_input_hook(m_ref):
        def hook(module, inputs, outputs):
            conv_inputs[id(m_ref)] = inputs[0].detach()
        return hook

    for _, m in quant_convs:
        m._capture_mode = True

    hooks = []
    for _, m in quant_convs:
        hooks.append(m.register_forward_hook(make_input_hook(m)))

    with torch.no_grad():
        _ = basic_block(block_input)

    for h in hooks:
        h.remove()

    for _, m in quant_convs:
        m._capture_mode = False

    for sub_name, m in quant_convs:
        inp = conv_inputs[id(m)]
        # β_z 随层走（构造时经 act_beta_z 写入）
        m_beta = m.act_quant.beta_z
        if FIX_AZ:
            # [EXP-V9] MinMax 量程: α_z ≡ 1, 跳过激活 GSS（不进 Adam/Step4）
            init_t = torch.ones((inp.shape[1],) if inp.dim() == 4 else (),
                                device=inp.device, dtype=inp.dtype)
        else:
            alpha_z_init = golden_section_search_act(inp, m.bit, m.z_max, beta=1.0,
                                                     beta_z=m_beta,
                                                     symmetric=m.act_quant.symmetric,
                                                     z_lo=getattr(m, 'z_lo', None))
            if torch.is_tensor(alpha_z_init):
                init_t = alpha_z_init.detach().to(device=inp.device, dtype=inp.dtype).clone()
            else:
                init_t = torch.tensor(alpha_z_init, device=inp.device, dtype=inp.dtype)
        m.alpha_z = nn.Parameter(init_t, requires_grad=not FIX_AZ)

    # ========== S1: GSS 粗搜初始化 α_w / β_w ==========
    for _, m in quant_convs:
        w = m.origin.weight.data
        if w.dim() == 4:
            m.w_max_per_chan = w.abs().view(w.shape[0], -1).max(dim=1)[0]
        else:
            m.w_max_per_chan = w.abs().max()

        with torch.no_grad():
            if _aw_frozen(m):
                # [EXP-V9] MinMax 裁剪: α_w ≡ 1, 跳过权重 GSS
                m.alpha_w = torch.ones_like(m.w_max_per_chan)
            else:
                alpha_init = golden_section_search_per_channel(
                    w, m.bit, m.w_max_per_chan, beta=W_BETA
                )
                m.alpha_w = alpha_init
            m.beta_w = torch.full_like(m.alpha_w, W_BETA)

    # ========== 阶段 1: Adam 联合优化 α_w + β_w + α_z ==========
    phase1_steps = PHASE1_STEPS
    params_ab = []
    for _, m in quant_convs:
        m.alpha_w = nn.Parameter(m.alpha_w.clone(), requires_grad=not _aw_frozen(m))
        m.beta_w = nn.Parameter(m.beta_w.clone(), requires_grad=not W_BETA_FREEZE)
        if not _aw_frozen(m):
            params_ab.append(m.alpha_w)
        if not W_BETA_FREEZE:
            params_ab.append(m.beta_w)
        if not FIX_AZ:
            params_ab.append(m.alpha_z)

    # [EXP-V9] 全部裁剪参数被冻结(FIX_AW+FIX_AZ+FREEZE)时 params_ab 为空,
    # 跳过 Phase 1（纯 AdaRound 档）; 否则正常联合优化
    if params_ab:
        opt_ab = Adam(params_ab, lr=lr)

        for step_p1 in range(phase1_steps):
            opt_ab.zero_grad()
            y_quant = basic_block(block_input)
            loss = F.mse_loss(y_quant, block_output_fp32)
            loss.backward()
            opt_ab.step()

            for _, m in quant_convs:
                if not _aw_frozen(m):
                    m.alpha_w.data.clamp_(0.5, 0.999)
                if not W_BETA_FREEZE:
                    m.beta_w.data.clamp_(0.1, 0.999)
                if not FIX_AZ:
                    m.alpha_z.data.clamp_(0.5, 0.999)
    else:
        print("    [EXP-V9] 无可训练 α/β 参数, 跳过 Phase 1 (纯 AdaRound 档)", flush=True)

    # ========== 阶段 2: 固定 α/β/α_z, 优化 AdaRound V ==========
    phase2_steps = AR_STEPS
    T_start = 1.0
    T_end = 0.01
    decay_rate = AR_DECAY

    for _, m in quant_convs:
        m.alpha_w.requires_grad = False
        m.beta_w.requires_grad = False
        m.alpha_z.requires_grad = False
        m.V = nn.Parameter(torch.zeros_like(m.origin.weight.data))   # KQuant 原版: V=0
        m.adaround_temp = T_start

    if phase2_steps > 0:
        params_v = [m.V for _, m in quant_convs]
        opt_v = Adam(params_v, lr=AR_LR)

        for step in range(phase2_steps):
            # 指数衰减退火
            temperature = T_start * (decay_rate ** step)
            temperature = max(temperature, T_end)   # 不低于终点温度

            for _, m in quant_convs:
                m.adaround_temp = temperature

            opt_v.zero_grad()
            y_quant = basic_block(block_input)
            mse = F.mse_loss(y_quant, block_output_fp32)
            if AR_LAMBDA > 0:
                reg = block_input.new_zeros(())
                for _, m in quant_convs:
                    h = torch.sigmoid(m.V) * (m.w_quant.zeta - m.w_quant.gamma) \
                        + m.w_quant.gamma
                    h = h.clamp(0.0, 1.0)
                    reg = reg + torch.mean(1.0 - torch.abs(2.0 * h - 1.0))
                loss = mse + AR_LAMBDA * reg
            else:
                loss = mse   # 纯 MSE + 退火
            loss.backward()
            opt_v.step()

    # ========== 写死最终权重 ==========
    with torch.no_grad():
        for _, m in quant_convs:
            w = m.origin.weight.data
            # soft weight at T=0.01 烘焙
            w_deq, _ = m.w_quant(
                w, m.alpha_w, m.beta_w, m.w_max_per_chan, V=m.V, temperature=0.01
            )
            m.origin.weight.data.copy_(w_deq)

            alpha_val = m.alpha_w.detach()
            beta_val = m.beta_w.detach()
            alpha_z_val = m.alpha_z.detach()

            for param_name in ['alpha_w', 'beta_w', 'V', 'alpha_z']:
                if param_name in m._parameters:
                    del m._parameters[param_name]

            object.__setattr__(m, 'alpha_w', alpha_val)
            object.__setattr__(m, 'beta_w', beta_val)
            object.__setattr__(m, 'alpha_z', alpha_z_val)   # 标量路径为 0-dim, per-channel 为 (C,)
            m._capture_mode = False


# ===================== 简化量化卷积层（敏感层 8-bit 对称 Min-Max，无 S1/S2）====================
class QuantizedConv2dSimple(nn.Module):
    """8-bit per-tensor 对称 Min-Max + RTN。conv1 与 downsample 的默认网格。

    abit/asym 仅 EXP-DS4B 探测用：abit≠bit 分离权重/激活位宽；asym=True 时激活
    按非负输入去符号位（用满 0..2^abit-1，权重仍对称）——仅适用于真正非负的
    tensor（如 ReLU 后的 shortcut 输入）。
    in_affine=True（仅 conv1 探针用）: 真·非对称 zero-point 量化
    scale=(max−min)/q_max, zp=round(−min/scale)，有符号输入（归一化图像）
    映射满 [0,255] 格——网络输入是 normalize 后的有符号 tensor，非负 clamp 会
    把负值清零（2026-10-19 r50 45.85% 崩塌根因）。"""

    def __init__(self, origin_conv, bit=8, abit=None, asym=False, in_affine=False):
        super().__init__()
        self.origin = origin_conv
        self.bit = bit
        self.q_max = (1 << (bit - 1)) - 1
        self.asym = asym
        self._in_affine = in_affine
        _eff_abit = abit or bit   # 激活位宽缺省跟随权重位宽
        # 原条件 (asym and abit) 在 abit=None 时恒假, asym=True 会静默退回对称——
        # 修正为按生效位宽取满格/去符号位; asym=True 且 abit 已设的旧配置取值不变。
        self.q_max_x = ((1 << _eff_abit) - 1) if (asym or in_affine) else (
            (1 << (_eff_abit - 1)) - 1)
        self.eps = 1e-8

        self.w_scale = None
        self.x_scale = None
        self.z_max = None
        self.x_zp = 0.0   # zero-point（仅 in_affine 时非零）

        self._capture_mode = True

    def calibrate(self, calib_inp):
        w = self.origin.weight.data
        calib_inp = calib_inp.detach()

        # 权重量化: per-tensor 对称 Min-Max
        w_max = w.abs().max()
        self.w_scale = w_max / self.q_max + self.eps

        w_q = torch.round(w / self.w_scale)
        w_q = torch.clamp(w_q, -self.q_max, self.q_max)
        w_deq = w_q * self.w_scale
        self.origin.weight.data.copy_(w_deq)

        # 激活量化: per-tensor Min-Max（asym 时去符号位, 非负输入用满 0..q_max_x）
        # in_affine: 真·非对称 zero-point（有符号输入映射满 [0, q_max_x] 格）
        # 若外部已设置 z_max（percentile 路径）, 则使用; 否则回退 abs().max()
        if self._in_affine:
            x_lo = calib_inp.min().item()
            x_hi = calib_inp.max().item()
            self.x_scale = (x_hi - x_lo) / self.q_max_x + self.eps
            self.x_zp = float(min(max(round(-x_lo / self.x_scale), 0), self.q_max_x))
        else:
            if self.z_max is None:
                self.z_max = calib_inp.abs().max().item()
            self.x_scale = self.z_max / self.q_max_x + self.eps

        self._capture_mode = False

    def _quantize_act(self, x):
        zp = self.x_zp
        x_q = torch.round(x / self.x_scale) + zp
        if self.asym or self._in_affine:
            x_q = torch.clamp(x_q, 0, self.q_max_x)
        else:
            x_q = torch.clamp(x_q, -self.q_max_x, self.q_max_x)
        # STE: 前向数值与 RTN 完全一致((x - x.detach()) 恒等于 0, 不引入浮点尾差),
        # 反向让梯度穿过量化(裸 round 的输入梯度恒为 0, 会把 CE 任务损失截断)
        return (x - x.detach()) + (x_q - zp) * self.x_scale

    def forward(self, x):
        if self._capture_mode:
            return self.origin(x)

        if self.z_max is not None:
            x = self._quantize_act(x)

        return self.origin(x)


# ===================== 量化全连接层（fc 8-bit 对称 Min-Max，无 S1/S2）====================
class QuantizedLinear(nn.Module):
    """8-bit per-tensor 对称 Min-Max + RTN。"""

    def __init__(self, origin_linear, bit=8):
        super().__init__()
        self.origin = origin_linear
        self.bit = bit
        self.q_max = (1 << (bit - 1)) - 1
        self.eps = 1e-8

        self.w_scale = None
        self.x_scale = None
        self.z_max = None

        self._capture_mode = True

    def calibrate(self, calib_inp):
        w = self.origin.weight.data
        calib_inp = calib_inp.detach()
        inp = calib_inp.flatten(1) if calib_inp.dim() > 2 else calib_inp

        # 权重量化
        w_max = w.abs().max()
        self.w_scale = w_max / self.q_max + self.eps

        w_q = torch.round(w / self.w_scale)
        w_q = torch.clamp(w_q, -self.q_max, self.q_max)
        w_deq = w_q * self.w_scale
        self.origin.weight.data.copy_(w_deq)

        # 激活量化
        if self.z_max is None:
            self.z_max = inp.abs().max().item()
        self.x_scale = self.z_max / self.q_max + self.eps

        self._capture_mode = False

    def forward(self, x):
        if self._capture_mode:
            return self.origin(x)

        if self.z_max is not None:
            x_q = torch.round(x / self.x_scale)
            x_q = torch.clamp(x_q, -self.q_max, self.q_max)
            # STE: 前向数值与 RTN 完全一致((x - x.detach()) 恒等于 0, 不引入浮点尾差),
            # 反向让梯度穿过量化(裸 round 输入梯度恒为 0)
            x = (x - x.detach()) + x_q * self.x_scale

        return self.origin(x)


class QuantizedConv2dSimpleAR(QuantizedConv2dSimple):
    """敏感层 8-bit 权重 AdaRound: 量化网格与 Simple 完全一致（对称 Min-Max）,
    只改取整方式——恒等初始化 σ(V)=frac(w/s) 使 soft 起点 == RTN（零额外误差）,
    退火优化 V 以「量化激活输入下的层输出 MSE」为目标, 最后硬烘焙。
    激活量化沿用 Simple 路径不变。

    pc=True: 逐输出通道权重 scale（用于 conv1——首层滤波器幅度差异最大,
             per-tensor 分辨率分配最吃亏）; pc=False: per-tensor（downsample）。
    """

    def __init__(self, origin_conv, bit=8, pc=False, tag="Conv1AR", abit=None, asym=False,
                 in_affine=False):
        super().__init__(origin_conv, bit, abit=abit, asym=asym, in_affine=in_affine)
        self._pc = pc
        self._tag = tag
        self.w_fp = origin_conv.weight.data.clone()   # 构造时权重仍为 FP（BN 融合后、校准前）
        self.V = None
        self._ar_mode = False
        self.adaround_temp = 1.0
        self.zeta = 1.1
        self.gamma = -0.1

    def calibrate(self, calib_inp):
        super().calibrate(calib_inp)      # 走一遍 Simple 标定（w_scale / z_max / x_scale）
        if self._pc:
            # per-channel: 逐输出通道 scale
            wmax = self.w_fp.abs().amax(dim=(1, 2, 3), keepdim=True)
            self.w_scale = wmax / self.q_max + self.eps
        self.origin.weight.data.copy_(self.w_fp)   # 恢复 FP: 烘焙推迟到 finalize

    def _x_quant(self, x):
        return self._quantize_act(x)

    def _soft_weight(self):
        g = self.w_fp / self.w_scale
        h = torch.sigmoid(self.V / self.adaround_temp) * (self.zeta - self.gamma) + self.gamma
        h = h.clamp(0.0, 1.0)
        return (torch.floor(g) + h) * self.w_scale

    def forward(self, x):
        if self._capture_mode:
            return self.origin(x)
        x_q = self._x_quant(x) if self.z_max is not None else x
        if self._ar_mode:
            o = self.origin
            return F.conv2d(x_q, self._soft_weight(), o.bias, o.stride,
                            o.padding, o.groups)
        return self.origin(x_q)

    def adaround_optimize(self, calib_inp):
        w = self.w_fp
        g = w / self.w_scale
        rest = (g - torch.floor(g)).clamp(1e-3, 1.0 - 1e-3)
        v0 = -torch.log((self.zeta - self.gamma) / (rest - self.gamma) - 1.0)
        self.V = nn.Parameter(v0.clone())
        x = calib_inp[:SAR_BATCH]
        x_q = self._x_quant(x)            # 部署口径: 激活量化参与目标
        o = self.origin
        y_ref = F.conv2d(x_q, w, o.bias, o.stride, o.padding, o.groups).detach()
        opt = Adam([self.V], lr=SAR_LR)
        self._ar_mode = True
        for step in range(SAR_STEPS):
            self.adaround_temp = max(1.0 * (AR_DECAY ** step), 0.01)
            opt.zero_grad()
            y = F.conv2d(x_q, self._soft_weight(), o.bias, o.stride, o.padding, o.groups)
            mse = F.mse_loss(y, y_ref)
            h = torch.sigmoid(self.V) * (self.zeta - self.gamma) + self.gamma
            reg = torch.mean(1.0 - torch.abs(2.0 * h.clamp(0.0, 1.0) - 1.0))
            (mse + AR_LAMBDA * reg).backward()
            opt.step()
        self._ar_mode = False
        with torch.no_grad():
            h = torch.sigmoid(self.V) * (self.zeta - self.gamma) + self.gamma
            w_round = (torch.floor(g) + (h >= 0.5).to(g.dtype)) * self.w_scale
            w_rtn = torch.round(g).clamp(-self.q_max, self.q_max) * self.w_scale
            print(f"    [{self._tag}] weight-MSE RTN {(w - w_rtn).pow(2).mean().item():.3e} "
                  f"-> AdaRound {(w - w_round).pow(2).mean().item():.3e}", flush=True)

    def finalize(self):
        with torch.no_grad():
            g = self.w_fp / self.w_scale
            h = torch.sigmoid(self.V) * (self.zeta - self.gamma) + self.gamma
            w_q = torch.floor(g) + (h >= 0.5).to(g.dtype)
            w_q = w_q.clamp(-self.q_max, self.q_max)
            self.origin.weight.data.copy_(w_q * self.w_scale)


# ===================== 量化层替换 =====================
def replace_layer_recursive(model, bit_main=BIT_MAIN, bit_sensitive=BIT_SENSITIVE,
                            parent_name=""):
    """按层名替换量化层:
      conv1      → QuantizedConv2dSimpleAR (8-bit, AdaRound, per-channel scale)
      fc         → QuantizedLinear (8-bit RTN)
      downsample → QuantizedConv2dSimpleAR (8-bit, AdaRound, per-tensor scale)
      layer* 卷积 → QuantizedConv2d (4-bit, 激活幂映射 β_z=0.5)
    """
    for name, child in model.named_children():
        full_name = f"{parent_name}.{name}" if parent_name else name

        # 敏感层 8-bit
        if full_name == _CFG["stem_conv"] and isinstance(child, nn.Conv2d):
            # 输入是 normalize 后的有符号 tensor → asym 探针用 zero-point 仿射
            # (in_affine), 非负 clamp 的 asym 会把负值清零（2026-10-19 崩塌根因）
            setattr(model, name, QuantizedConv2dSimpleAR(child, bit=bit_sensitive,
                                                         pc=True, tag="Conv1AR",
                                                         in_affine=bool(CONV1_IN_ASYM)))
        elif full_name == _CFG["fc"] and isinstance(child, nn.Linear):
            setattr(model, name, QuantizedLinear(child, bit=bit_sensitive))
        elif _CFG["proj_token"] and _CFG["proj_token"] in full_name and isinstance(child, nn.Conv2d):
            if DS_MAIN:
                # 主线化: 与主路卷积同待遇（含 ActPMax/ActPow/AdaRound/Step4, 由块重建吸收）
                # layer1.0 投影 ds 的输入同样是 conv1 输出 → L1IN_ABIT 探针下同提 8-bit
                _ds_abit = L1IN_ABIT if (L1IN_ABIT and full_name == _CFG.get("l1in_ds")) else None
                setattr(model, name, QuantizedConv2d(child, bit=BIT_MAIN,
                                                     act_beta_z=BETA_Z, abit=_ds_abit))
            else:
                _ds_tag = f"DS W{DS_WBIT}A{DS_ABIT}{'asym' if DS_ASYM else ''}-AR"
                setattr(model, name, QuantizedConv2dSimpleAR(
                    child, bit=DS_WBIT, pc=False, abit=DS_ABIT,
                    asym=bool(DS_ASYM), tag=_ds_tag))

        # 主线 4-bit（L1–L4 全层激活幂映射）
        # ASQ_L1IN_ABIT=8: layer1.0.conv1 的输入激活（=conv1 输出）提至 8-bit, 权重仍 4-bit
        elif isinstance(child, nn.Conv2d):
            _ab = L1IN_ABIT if (L1IN_ABIT and full_name == _CFG.get("l1in_conv")) else None
            setattr(model, name, QuantizedConv2d(child, bit=bit_main, act_beta_z=BETA_Z,
                                                 abit=_ab))
        elif isinstance(child, nn.Linear):
            setattr(model, name, QuantizedLinear(child, bit=bit_main))
        else:
            replace_layer_recursive(child, bit_main, bit_sensitive, full_name)
    return model


# ===================== ImageNet 数据集加载 =====================
def get_imagenet_loader(batch_size=64):
    train_trans = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    val_trans = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    try:
        train_set = torchvision.datasets.ImageNet(root=DATA_ROOT, split="train", transform=train_trans)
        val_set = torchvision.datasets.ImageNet(root=DATA_ROOT, split="val", transform=val_trans)
    except Exception:
        from torchvision.datasets import ImageFolder
        train_set = ImageFolder(root=os.path.join(DATA_ROOT, "train"), transform=train_trans)
        val_set = ImageFolder(root=os.path.join(DATA_ROOT, "val"), transform=val_trans)

    calib_idx = np.random.choice(len(train_set), min(CALIB_SAMPLE_NUM, len(train_set)), replace=False)
    calib_set = Subset(train_set, calib_idx)

    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                            num_workers=4, pin_memory=True)
    calib_loader = DataLoader(calib_set, batch_size=batch_size, shuffle=False,
                              num_workers=4, pin_memory=True)
    return val_loader, calib_loader


# ===================== CIFAR-100 数据集加载（resnet20_cifar100）=====================
# 与 BRECQ/QDrop/PD-Quant 三合一移植共用同一份自训 FP32 ckpt 的口径：
# 校准 = train 集 50k 中 seed=42 np.random.choice 抽 1024（与 ImageNet 入口同一调用语义），
# transform 一律 ToTensor+Normalize（无增广，确定性）；评测 = test 集 10000 张。
CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)


def get_cifar100_loader(batch_size=64):
    tf_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])
    tf_calib = tf_test
    if CIFAR_CALIB_AUG:
        # 与 ImageNet 入口一致: 校准走增广 train transform（评测不变）
        tf_calib = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
        ])
    train_set = torchvision.datasets.CIFAR100(root=DATA_ROOT, train=True,
                                              download=False, transform=tf_calib)
    val_set = torchvision.datasets.CIFAR100(root=DATA_ROOT, train=False,
                                            download=False, transform=tf_test)

    calib_idx = np.random.choice(len(train_set), min(CALIB_SAMPLE_NUM, len(train_set)),
                                 replace=False)
    calib_set = Subset(train_set, calib_idx)

    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                            num_workers=4, pin_memory=True)
    calib_loader = DataLoader(calib_set, batch_size=batch_size, shuffle=False,
                              num_workers=4, pin_memory=True)
    return val_loader, calib_loader


# ===================== 模型评估 =====================
@torch.no_grad()
def evaluate(model, loader, max_batches=0):
    model.eval()
    correct = 0
    total = 0
    pbar = tqdm(loader, desc="Evaluating")
    for bi, (img, label) in enumerate(pbar):
        if max_batches and bi >= max_batches:
            break
        img, label = img.to(DEVICE), label.to(DEVICE)
        out = model(img)
        _, pred = torch.max(out, dim=1)
        total += label.size(0)
        correct += (pred == label).sum().item()
    pbar.close()

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    return 100.0 * correct / total


# ===================== 内存安全的百分位数计算 =====================
def percentile_tensor(x, q=0.999, max_samples=10_000_000, use_abs=True):
    # use_abs=True: |x| 分位数（z_max 口径，历史行为不变）。
    # use_abs=False: 有符号分位数（signed-affine 的 z_lo/z_hi 双端；q<0.5 取下尾 topk）。
    flat = (x.abs() if use_abs else x).flatten()
    n = flat.numel()

    if n <= max_samples:
        return torch.quantile(flat, q).item()

    if q >= 0.5:
        k = max(1, int(n * (1 - q)))
        return torch.topk(flat, k).values.min().item()
    k = max(1, int(n * q))
    return torch.topk(flat, k, largest=False).values.max().item()


# ===================== 模型选择（ASQ_MODEL 环境变量）====================
# 本脚本为 light 专用版（2026-11-18 剥离）：仅支持
#   mobilenet_v2 / regnet_x_800mf / regnet_x_3_2gf / mnasnet1_0 / resnet20_cifar100
# ResNet-18/34/50/101/152 已剥离至 asquant_v10.py（ImageNet 系列专用）。
MODEL_NAME = _env("ASQ_MODEL", "mobilenet_v2")

# ---- 逐架构定稿默认（2026-11-18 烘焙，v10.3 2026-11-25 增补 W_BETA；零 env 运行
# = 各架构实测最优口径）----
# 注意: BETA_Z/W_BETA/SIGNED_AFFINE/DEEP_SYM_PC/BIAS_CORR/ACT_PMAX_MAXC 在模块前部
# （约 240-300 行）已按全局默认读取过一次——那时 ASQ_MODEL 尚未解析。
# 此处按架构 setdefault 注入后必须原地重读这 6 个常量（下游全部消费点——
# replace_layer_recursive / blockwise_calibrate 的 W_BETA 分支 / 主流程 Step 1 /
# [Config] 回显 / QUANT_DESC 重建——均在此之后执行，重读即生效；_quant_exec 子进程
# 内部自行读 env，注入值随环境继承自然生效）。setdefault 语义保证显式 env 优先，
# 消融档可复现。
_PER_ARCH_ENV_DEFAULTS = {
    # MobileNetV2: hybrid（C<=128 signed conv affine / 深层 sym）+ 深层 sym
    # 逐通道 z_max + β_w=1.0 冻结（dw 网不加权重幂映射）→ 58.66（v10.3；v10.2 @β_w0.5 = 55.03）
    "mobilenet_v2":      dict(ASQ_SIGNED_AFFINE="2", ASQ_DEEP_SYM_PC="1",
                              ASQ_W_BETA="1.0"),
    # MnasNet1.0: hybrid + dpc + 偏置校正 + MAXC=256 + β_w=1.0 冻结 + β_z=0.75
    # → 58.90（v10.4；v10.3 @β_z0.5 = 56.94；v10.2 @β_w0.5 = 56.40）
    "mnasnet1_0":        dict(ASQ_SIGNED_AFFINE="2", ASQ_DEEP_SYM_PC="1",
                              ASQ_BIAS_CORR="1", ASQ_ACT_PMAX_MAXC="256",
                              ASQ_W_BETA="1.0", ASQ_BETA_Z="0.75"),
    # RegNet 两网: signed conv 零命中, hybrid/dpc 天然 no-op, 全局默认即定稿
    "regnet_x_800mf":    {},
    "regnet_x_3_2gf":    {},
    # CIFAR-100 ResNet-20: β_z per-dataset 定案（ImageNet 0.5 / CIFAR 0.75）→ 66.97
    "resnet20_cifar100": dict(ASQ_BETA_Z="0.75"),
}
for _k, _v in _PER_ARCH_ENV_DEFAULTS.get(MODEL_NAME, {}).items():
    os.environ.setdefault(_k, _v)

BETA_Z = _env("ASQ_BETA_Z", 0.5)                    # 重读: 逐架构默认已注入
W_BETA = _env("ASQ_W_BETA", 0.5)                    # 重读: 逐架构默认已注入（v10.3）
SIGNED_AFFINE = _env("ASQ_SIGNED_AFFINE", 0)
assert SIGNED_AFFINE in (0, 1, 2), f"ASQ_SIGNED_AFFINE 只支持 0/1/2, 收到 {SIGNED_AFFINE}"
DEEP_SYM_PC = _env("ASQ_DEEP_SYM_PC", 0)
assert DEEP_SYM_PC in (0, 1), f"ASQ_DEEP_SYM_PC 只支持 0/1, 收到 {DEEP_SYM_PC}"
BIAS_CORR = _env("ASQ_BIAS_CORR", 0)
assert BIAS_CORR in (0, 1), f"ASQ_BIAS_CORR 只支持 0/1, 收到 {BIAS_CORR}"
ACT_PMAX_MAXC = _env("ASQ_ACT_PMAX_MAXC", 128)

# QUANT_DESC 在前部按全局默认构建过一次, 此处用生效值重建（仅影响末行日志标签）
QUANT_DESC = (f"W4A4 + ActPC + ActPMax(C<={ACT_PMAX_MAXC}) + ActPow(beta_z={BETA_Z}) "
              f"+ TempAnnealAdaRound + Sensitive8(conv1/fc) "
              + (f"+ DS主线化({'两阶段' if DS_PASS2 else '联合'},块级吸收) " if DS_MAIN else
                 f"+ DS W{DS_WBIT}A{DS_ABIT}{'asym' if DS_ASYM else ''}-AR ")
              + (f"+ conv1输出A{L1IN_ABIT}bit " if L1IN_ABIT else "")
              + (f"+ conv1输入zp-asym " if CONV1_IN_ASYM else "")
              + (f"[V10: Wβ={W_BETA}{'冻' if W_BETA_FREEZE else 'Adam'}"
                 f"{' α_w=1' if FIX_AW else ''}{' α_z=1' if FIX_AZ else ''}] ")
              + f"+ Step4_alpha_z [V10 定线]")


# ---- CIFAR-100 ResNet-20（2026-11-17 扩展）----
# 结构/命名与 train_resnet20_cifar100.py 完全一致（共用 FP32 ckpt strict 直载）：
# stem 3x3/s1 16ch 无 maxpool，三级 [16,32,64]×3 BasicBlock，downsample=1x1 conv+BN，
# AdaptiveAvgPool(1)+fc(100)。初始化省略（权重一律由 ckpt 载入覆盖）。
def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)


class BasicBlockCifar(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class ResNetCifar(nn.Module):
    """CIFAR 风格 ResNet：stem 3x3/s1，无 maxpool，三级 width=[16,32,64]。"""

    def __init__(self, block=BasicBlockCifar, depth=20, width=(16, 32, 64), num_classes=100):
        super().__init__()
        n = (depth - 2) // 6
        assert depth in (20, 32, 44, 56), 'CIFAR ResNet depth 需满足 depth=6n+2'
        self.inplanes = width[0]
        self.conv1 = conv3x3(3, width[0])
        self.bn1 = nn.BatchNorm2d(width[0])
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(block, width[0], n, stride=1)
        self.layer2 = self._make_layer(block, width[1], n, stride=2)
        self.layer3 = self._make_layer(block, width[2], n, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(width[2] * block.expansion, num_classes)

    def _make_layer(self, block, planes, blocks, stride):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )
        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer3(self.layer2(self.layer1(x)))
        x = self.avgpool(x).flatten(1)
        return self.fc(x)

_MODEL_BUILDERS = {
    # ===== 轻量网（v10-light 定稿, 2026-11-12; light 专用化 2026-11-18）=====
    "regnet_x_800mf": (models.regnet_x_800mf, models.RegNet_X_800MF_Weights.IMAGENET1K_V1),
    "regnet_x_3_2gf": (models.regnet_x_3_2gf, models.RegNet_X_3_2GF_Weights.IMAGENET1K_V1),
    "mnasnet1_0": (models.mnasnet1_0, models.MNASNet1_0_Weights.IMAGENET1K_V1),
    "mobilenet_v2": (models.mobilenet_v2, models.MobileNet_V2_Weights.IMAGENET1K_V1),
    # ===== CIFAR-100 扩展（2026-11-17）：自建类 + 本地共用 ckpt（build_fp32_model 特判）=====
    "resnet20_cifar100": None,
}


def build_fp32_model(name):
    if name == "resnet20_cifar100":
        model = ResNetCifar(depth=20, num_classes=100)
        sd = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=True)
        model.load_state_dict(sd, strict=True)
        print(f"[Ckpt] {CKPT_PATH} loaded (strict, {len(sd)} tensors)", flush=True)
        _meta = os.path.splitext(CKPT_PATH)[0] + ".meta.json"
        if os.path.exists(_meta):
            try:
                import json as _json
                with open(_meta) as _f:
                    print(f"[Ckpt] meta: {_json.load(_f)}", flush=True)
            except Exception:
                pass
        return model.to(DEVICE)
    if name not in _MODEL_BUILDERS or _MODEL_BUILDERS[name] is None:
        raise ValueError(f"ASQ_MODEL 只支持 {list(_MODEL_BUILDERS)}，收到: {name}")
    builder, weights = _MODEL_BUILDERS[name]
    return builder(weights=weights).to(DEVICE)


# ===================== 轻量网架构适配层（v10-light, 2026-11-12）=====================
# 口径与 v10 在 ResNet 上的定稿逐条对应：
#   stem 首 conv  -> SimpleAR 8-bit（per-channel + zp-asym，同 ResNet conv1）
#   fc            -> 8-bit RTN（RegNet 顶层 fc；MV2/MnasNet = classifier.1）
#   proj (RegNet) -> 主线 4-bit（对应 downsample 的 DS_MAIN 主线化，含 DS_PASS2 两阶段）
#   L1IN8         -> 首单元首 conv（+RegNet 首块 proj conv）输入激活 8-bit，
#                    对应 ResNet 的 layer1.0.conv1 / layer1.0.downsample.0
#   重建单元      -> RegNet=ResBottleneckBlock / MV2=InvertedResidual /
#                    MnasNet=_InvertedResidual；不在块内的主线 conv（mnasnet 平铺
#                    dw/pw 与尾部 1x1、MV2 features.18）作为 singleton 单元，
#                    单元顺序由前向钩子探测（ResNet 上探测序 == 原 DFS 序，零变化）。
from torchvision.models.regnet import ResBottleneckBlock as _RegBlock
from torchvision.models.mobilenetv2 import InvertedResidual as _MV2Block
from torchvision.models.mnasnet import _InvertedResidual as _MnasBlock


def _stem_regnet(m, x):
    return m.stem(x)


def _stem_mnas(m, x):
    for i in range(3):   # layers.0 stem conv / .1 bn(融合后 Identity) / .2 relu
        x = m.layers[i](x)
    return x


def _stem_mv2(m, x):
    return m.features[0](x)


def _stem_cifar(m, x):
    return m.relu(m.bn1(m.conv1(x)))   # CIFAR stem: 3x3/s1，无 maxpool（bn1 融合后为 Identity）


_REGNET_CFG = dict(stem_fn=_stem_regnet, block_cls=(_RegBlock,),
                   stem_conv="stem.0", fc="fc", proj_token="proj")
_ARCH_CFG = {
    # CIFAR-100 ResNet-20：stem/fc/proj 命名与 ImageNet ResNet 同构；
    # l1in_ds 永不命中（layer1.0 无 downsample）
    "resnet20_cifar100": dict(stem_fn=_stem_cifar, block_cls=(BasicBlockCifar,),
                              stem_conv="conv1", fc="fc", proj_token="downsample",
                              l1in_conv="layer1.0.conv1", l1in_ds="layer1.0.downsample.0"),
    "regnet_x_800mf": _REGNET_CFG, "regnet_x_3_2gf": _REGNET_CFG,
    "mnasnet1_0": dict(stem_fn=_stem_mnas, block_cls=(_MnasBlock,),
                       stem_conv="layers.0", fc="classifier.1", proj_token=None),
    "mobilenet_v2": dict(stem_fn=_stem_mv2, block_cls=(_MV2Block,),
                         stem_conv="features.0.0", fc="classifier.1", proj_token=None),
}
if MODEL_NAME not in _ARCH_CFG:
    raise ValueError(f"ASQ_MODEL 只支持 {list(_ARCH_CFG)}"
                     f"（ResNet-18/34/50/101/152 已剥离至 asquant_v10.py），收到: {MODEL_NAME}")
_CFG = _ARCH_CFG[MODEL_NAME]


def get_ordered_units(model, calib_data):
    """前向钩子探测「块 + 块外主线 conv(singleton)」的真实执行顺序。"""
    units = {}
    for n, m in model.named_modules():
        if isinstance(m, _CFG["block_cls"]) or isinstance(m, QuantizedConv2d):
            units[n] = m
    covered = {id(sm) for n, bm in units.items() if not isinstance(bm, QuantizedConv2d)
               for _, sm in bm.named_modules()}
    units = {n: m for n, m in units.items()
             if isinstance(m, _CFG["block_cls"]) or id(m) not in covered}
    order, handles = [], []
    for n, m in units.items():
        handles.append(m.register_forward_hook(lambda mod, inp, out, n=n: order.append(n)))
    for m in model.modules():
        if hasattr(m, "_capture_mode"):
            m._capture_mode = True
    with torch.no_grad():
        _ = model(calib_data[:8])
    for h in handles:
        h.remove()
    return [(n, units[n]) for n in order]


# ===================== 主实验入口 =====================
if __name__ == "__main__":
    BATCH_SIZE = 32
    if MODEL_NAME == "resnet20_cifar100":
        val_loader, calib_loader = get_cifar100_loader(VAL_BATCH)
    else:
        val_loader, calib_loader = get_imagenet_loader(VAL_BATCH)

    calib_batches = []
    calib_seen = 0
    for imgs, _ in calib_loader:
        calib_batches.append(imgs)
        calib_seen += imgs.shape[0]
        if calib_seen >= CALIB_SAMPLE_NUM:
            break
    calib_data_all = torch.cat(calib_batches, dim=0)[:CALIB_SAMPLE_NUM].to(DEVICE)
    print(f"[Calib] Fixed {calib_data_all.shape[0]} samples loaded.", flush=True)

    # 启动配置回显: 把关键开关的生效值打进日志（防止环境变量被静默忽略）
    print(f"[Config] model={MODEL_NAME} BETA_Z(L1-L4)={BETA_Z} "
          f"ActPMax(C<={ACT_PMAX_MAXC}) "
          f"SignedAct={'sym' if SIGNED_AFFINE == 0 else ('affine' if SIGNED_AFFINE == 1 else 'hybrid')} "
          f"AR(DECAY={AR_DECAY},STEPS={AR_STEPS},LAMBDA={AR_LAMBDA}) "
          f"P1_STEPS={PHASE1_STEPS} ADAM_STEPS={ADAM_STEPS} "
          f"SAR(STEPS={SAR_STEPS},BATCH={SAR_BATCH}) "
          + (f"DS_MAIN=1(W{BIT_MAIN}{',两阶段' if DS_PASS2 else ''}, 块级吸收) " if DS_MAIN else
             f"DS(W{DS_WBIT}A{DS_ABIT}{',asym' if DS_ASYM else ''}) ")
          + (f"[V10:W_BETA={W_BETA},FREEZE={W_BETA_FREEZE},FIX_AW={FIX_AW},FIX_AZ={FIX_AZ}] "
             if (W_BETA != 0.5 or W_BETA_FREEZE or FIX_AW or FIX_AZ) else "")
          + f"CALIB={CALIB_SAMPLE_NUM} BLOCK_CALIB={BLOCKWISE_CALIB_NUM}", flush=True)

    fp32_model = build_fp32_model(MODEL_NAME)
    fp32_model.eval()

    print("\n[Preprocess] Fusing Conv + BN layers ...", flush=True)
    fp32_model = fuse_model_bn(fp32_model)
    print("[Preprocess] BN fusion completed.", flush=True)

    if SKIP_FP_EVAL:
        print("[FP32 Eval] Skipped (ASQ_SKIP_FP_EVAL=1)", flush=True)
        fp32_acc = float("nan")
    else:
        fp32_acc = evaluate(fp32_model, val_loader)
        print(f"\n[FP32 Baseline (BN Fused)] {MODEL_NAME} Top-1 Acc: {fp32_acc:.2f}%", flush=True)

    quant_model = copy.deepcopy(fp32_model)
    quant_model = replace_layer_recursive(quant_model)
    quant_model.eval()

    ORDERED_UNITS = get_ordered_units(quant_model, calib_data_all)
    print(f"[Arch] {len(ORDERED_UNITS)} reconstruction units "
          f"(first: {ORDERED_UNITS[0][0]}, last: {ORDERED_UNITS[-1][0]})", flush=True)
    if L1IN_ABIT and "l1in_conv" not in _CFG:
        # 轻量网 L1IN8 等价物：首单元首 conv（+首块内 proj conv）输入激活 8-bit
        _uname, _ub = ORDERED_UNITS[0]
        _first_done = False
        for _sn, _sm in _ub.named_modules():
            if isinstance(_sm, QuantizedConv2d):
                _is_proj = bool(_CFG["proj_token"]) and _CFG["proj_token"] in _sn
                if (not _first_done and not _is_proj) or _is_proj:
                    _sm.act_quant = ActQuantizer(L1IN_ABIT, symmetric=False,
                                                 beta_z=_sm.act_quant.beta_z)
                    print(f"[L1IN8] {_uname}.{_sn or '<self>'} input act -> "
                          f"{L1IN_ABIT}-bit", flush=True)
                if not _is_proj:
                    _first_done = True

    # ============================================================
    # Step 1: 收集所有量化层的输入和 z_max（顺序传播，FP32 模式）
    # ============================================================
    for m in quant_model.modules():
        if hasattr(m, "_capture_mode"):
            m._capture_mode = True

    layer_inputs = defaultdict(list)   # Simple/Linear 存完整输入（Step 2 用, ~6GB）
    layer_stats = defaultdict(list)    # QuantizedConv2d 只存有符号抽样（r101 内存安全）
    layer_pchan = defaultdict(list)    # QuantizedConv2d 存每通道抽样 (rows, C)
    layer_pchan_signed = defaultdict(list)  # [IR1] C>MAXC 层补采的逐通道符号抽样
    layer_mins = {}                    # 每层输入最小值（符号检测用，标量）
    layer_map = {}
    hooks = []

    def make_hook(name, module, keep_input):
        def hook(module, inputs, outputs):
            inp = inputs[0].detach()
            bmin = inp.min().item()
            layer_mins[name] = min(layer_mins.get(name, 0.0), bmin)
            if keep_input:
                layer_inputs[name].append(inp.cpu())
            elif inp.shape[1] >= ACT_PMAX_MINC \
                    and (ACT_PMAX_MAXC == 0 or inp.shape[1] <= ACT_PMAX_MAXC) \
                    and isinstance(module, QuantizedConv2d) and inp.dim() == 4:
                # per-channel 有符号抽样: reshape 成 (N*H*W, C) 后按行子采样
                # 每通道样本预算 = max(500k/C, 1024)（全管线每层 ≤ 千万级元素, RAM 安全）
                # （存符号值: z_max 取 abs 后分位——与 abs 后抽样逐位一致;
                #  signed-affine 的 z_lo/z_hi 双端分位也从同一份样本算）
                C = inp.shape[1]
                budget = max(500_000 // C, 1024)
                xr = inp.permute(0, 2, 3, 1).reshape(-1, C)
                if xr.shape[0] > budget:
                    idx = torch.randperm(xr.shape[0], device=xr.device)[:budget]
                    xr = xr[idx]
                layer_pchan[name].append(xr.cpu())
            else:
                flat = inp.flatten()   # 有符号抽样（z_max=|x| 分位, abs 与抽样可交换）
                if flat.numel() > 1_000_000:   # 每层最多存 100 万 |x| 抽样（4MB）
                    idx = torch.randperm(flat.numel(), device=flat.device)[:1_000_000]
                    flat = flat[idx]
                layer_stats[name].append(flat.cpu())
            # [IR1] signed-affine: C>MAXC 的 4-bit conv 额外存逐通道符号抽样。
            # 实测（2026-11-13, MV2 真值）深层残差流重尾, scalar 双端量程被离群极值
            # 撑爆 → f.15-17 rel MSE 为对称档 3-4 倍; per-channel 双端分位隔离离群
            # 通道。仅用于 affine 的 z_lo/z_hi, z_max 仍走原路径（AFFINE=0 零回归）。
            if (SIGNED_AFFINE == 1 or (SIGNED_AFFINE == 2 and DEEP_SYM_PC)) \
                    and isinstance(module, QuantizedConv2d) and inp.dim() == 4 \
                    and name in layer_stats:
                C = inp.shape[1]
                budget = max(500_000 // C, 1024)
                xr = inp.permute(0, 2, 3, 1).reshape(-1, C)
                if xr.shape[0] > budget:
                    idx = torch.randperm(xr.shape[0], device=xr.device)[:budget]
                    xr = xr[idx]
                layer_pchan_signed[name].append(xr.cpu())
        return hook

    for name, m in quant_model.named_modules():
        if hasattr(m, "calibrate") or hasattr(m, "z_max"):
            keep = isinstance(m, (QuantizedConv2dSimple, QuantizedLinear))
            hooks.append(m.register_forward_hook(make_hook(name, m, keep)))
            layer_map[name] = m

    print("\n[Step 1] Collecting layer-wise inputs and activation ranges (FP32 mode)...", flush=True)
    with torch.no_grad():
        for i in range(0, len(calib_data_all), BATCH_SIZE):
            batch = calib_data_all[i:i+BATCH_SIZE]
            _ = quant_model(batch)

    for h in hooks:
        h.remove()

    for name in layer_inputs:
        layer_inputs[name] = torch.cat(layer_inputs[name], dim=0)[:CALIB_SAMPLE_NUM].to(DEVICE)

    print("\n[Step 1] Computing activation percentiles for z_max "
          "(q=0.999 per-channel for C<={}, 0.99999 scalar otherwise)...".format(ACT_PMAX_MAXC),
          flush=True)
    for name, m in layer_map.items():
        if name in layer_inputs:
            m.z_max = percentile_tensor(layer_inputs[name].flatten(), q=0.99999)
        elif name in layer_pchan:
            # per-channel z_max: 对累积抽样 (rows, C) 逐通道取分位数
            cat = torch.cat(layer_pchan[name], dim=0)
            rows_cap = max(8_000_000 // cat.shape[1], 1024)   # torch.quantile 元素数上限保护
            if cat.shape[0] > rows_cap:
                idx = torch.randperm(cat.shape[0])[:rows_cap]
                cat = cat[idx]
            m.z_max = torch.quantile(cat.abs(), 0.999, dim=0).to(DEVICE)
            if name.startswith("layer4"):
                print(f"    [ActPMax] {name}: z_max per-channel "
                      f"[{m.z_max.min():.4f}, {m.z_max.max():.4f}]", flush=True)
        else:
            m.z_max = percentile_tensor(torch.cat(layer_stats[name]).abs(), q=0.99999)

    # 符号检测：实测输入含负值的 QuantizedConv2d（MV2/MnasNet 的 expand/tail 等，
    # 输入来自线性 pw/BN 输出而非 ReLU）激活量化器须支持负值——非对称 [0, clip]
    # 会把负值全部钳到 0。ResNet/RegNet 全部 conv 输入都在 ReLU 之后，0 翻转，
    # 行为与 v10 定稿逐位一致（零回归）。
    #   SIGNED_AFFINE=0（默认）: 对称模式，z_max 本就是 |x| 分位数直接适用。
    #   SIGNED_AFFINE=1        : 零点非对称（affine）——实测残差流逐通道 |mean|/std
    #     中位 ~1.0-1.3（非零中心），对称网格浪费至多一半量程；affine 用满 16 级
    #     且 clip 中心自由（z_lo/z_max=R 双端分位, α 双端收缩, β_z 强制 1.0）。
    #   SIGNED_AFFINE=2        : 混合档——仅 C<=MAXC 的 signed conv 走 affine（实测
    #     2026-11-13 MV2 真值：中段 f.2~14 affine 块级 MSE 稳定优 5-8%）；深层
    #     C>MAXC signed conv 回对称+β_z=0.5（重尾残差流下幂映射尾部鲁棒性更强：
    #     全 affine 档 f.17 rel MSE 3.34e-1 反而劣于 sym 2.25e-1，端到端 46.97<
    #     48.82 的缺口集中于深层 4 层）。
    n_signed = 0
    n_aff = 0
    n_pc = 0
    for name, m in layer_map.items():
        if isinstance(m, QuantizedConv2d) and layer_mins.get(name, 0.0) < -1e-6:
            use_affine = (SIGNED_AFFINE == 1) or \
                         (SIGNED_AFFINE == 2 and name in layer_pchan)
            if use_affine:
                if name in layer_pchan:
                    # per-channel 双端分位（pchan 口径与 z_max 的 q=0.999 对齐）
                    cat = torch.cat(layer_pchan[name], dim=0)
                    rows_cap = max(8_000_000 // cat.shape[1], 1024)
                    if cat.shape[0] > rows_cap:
                        idx = torch.randperm(cat.shape[0])[:rows_cap]
                        cat = cat[idx]
                    z_lo_t = torch.quantile(cat, 0.001, dim=0)
                    z_hi_t = torch.quantile(cat, 0.999, dim=0)
                elif name in layer_pchan_signed:
                    # [IR1] C>MAXC 深层：补采的逐通道符号抽样，隔离重尾离群通道
                    cat = torch.cat(layer_pchan_signed[name], dim=0)
                    rows_cap = max(8_000_000 // cat.shape[1], 1024)
                    if cat.shape[0] > rows_cap:
                        idx = torch.randperm(cat.shape[0])[:rows_cap]
                        cat = cat[idx]
                    z_lo_t = torch.quantile(cat, 0.001, dim=0)
                    z_hi_t = torch.quantile(cat, 0.999, dim=0)
                else:
                    cat = torch.cat(layer_stats[name])
                    # 有符号双端分位（percentile_tensor 默认内部取 abs，必须显式关）
                    z_lo_t = percentile_tensor(cat, q=0.00001, use_abs=False)
                    z_hi_t = percentile_tensor(cat, q=0.99999, use_abs=False)
                _bit = m.act_quant.bit   # 保留 L1IN8 等位宽覆盖
                m.act_quant = ActQuantizer(bit=_bit, affine=True, beta_z=1.0)
                z_lo_t = torch.as_tensor(z_lo_t, dtype=torch.float32)
                z_hi_t = torch.as_tensor(z_hi_t, dtype=torch.float32)
                m.z_lo = z_lo_t.to(DEVICE)
                m.z_max = (z_hi_t - z_lo_t).clamp(min=1e-6).to(DEVICE)
                n_aff += 1
            else:
                m.act_quant.symmetric = True
                m.act_quant.q_max = (1 << (m.act_quant.bit - 1)) - 1
                if SIGNED_AFFINE == 2 and DEEP_SYM_PC and name in layer_pchan_signed:
                    # [IR2] 深层 sym 逐通道 z_max：|x| q=0.999（pchan 口径），
                    # 隔离重尾离群通道——与 affine 档 per-channel 化同一论证，
                    # 但保留对称网格 + β_z=0.5 幂映射的尾部鲁棒性。
                    cat = torch.cat(layer_pchan_signed[name], dim=0)
                    rows_cap = max(8_000_000 // cat.shape[1], 1024)
                    if cat.shape[0] > rows_cap:
                        idx = torch.randperm(cat.shape[0])[:rows_cap]
                        cat = cat[idx]
                    m.z_max = torch.quantile(cat.abs(), DEEP_SYM_PC_Q, dim=0) \
                                  .clamp(min=1e-6).to(DEVICE)
                    n_pc += 1
            n_signed += 1
    _mode = {0: 'symmetric', 1: 'affine (zero-point asym)',
             2: 'hybrid (C<=MAXC affine, deep sym)'}[SIGNED_AFFINE]
    print(f"[Step 1] signed-input QuantizedConv2d -> {_mode} "
          f"act quant: {n_signed}"
          + (f" (affine {n_aff} / sym {n_signed - n_aff})" if SIGNED_AFFINE == 2 else "")
          + (f" [deep sym per-channel z_max: {n_pc}, q={DEEP_SYM_PC_Q}]"
             if DEEP_SYM_PC else ""),
          flush=True)

    del layer_stats, layer_pchan, layer_pchan_signed
    import gc
    gc.collect()

    # ============================================================
    # Step 2: Calibrating Simple layers (8-bit) + 敏感层权重 AdaRound
    # ============================================================
    simple_layers = [(n, m) for n, m in layer_map.items()
                     if isinstance(m, (QuantizedConv2dSimple, QuantizedLinear))]

    print(f"\n[Step 2] Calibrating Simple layers (8-bit) ...", flush=True)
    for name, m in tqdm(simple_layers, desc="Simple Layers"):
        m.calibrate(layer_inputs[name])

    # conv1/downsample 权重 AdaRound 精化（Step 2 烘焙 RTN 后立即做, Step 3 捕获前硬烘焙）
    for name, m in simple_layers:
        if isinstance(m, QuantizedConv2dSimpleAR):
            print(f"[SimpleAR] Optimizing {name} V (steps={SAR_STEPS}, "
                  f"batch={SAR_BATCH}) ...", flush=True)
            m.adaround_optimize(layer_inputs[name])
            m.finalize()

    # Step 2 完成后删除 layer_inputs 释放显存
    del layer_inputs, layer_map
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("[Memory] Cleared layer_inputs cache, GPU memory released.", flush=True)

    # ============================================================
    # Step 3: Block-wise Reconstruction（分批前置层，避免 OOM）
    # ============================================================
    basic_blocks = ORDERED_UNITS

    print(f"\n[Step 3] Block-wise Reconstruction for {len(basic_blocks)} blocks "
          f"(using {BLOCKWISE_CALIB_NUM}/{CALIB_SAMPLE_NUM} samples for Adam)...", flush=True)

    if DW_AW_FREE and FIX_AW:
        _n_dw = sum(1 for _, m in quant_model.named_modules()
                    if isinstance(m, QuantizedConv2d) and not _aw_frozen(m))
        print(f"[Step 3] dw alpha_w free (GSS + Phase1 Adam): {_n_dw}", flush=True)

    # 前置层分批处理，中间结果存 CPU
    x_list = []
    with torch.no_grad():
        for i in range(0, len(calib_data_all), BATCH_SIZE):
            batch = calib_data_all[i:i+BATCH_SIZE]
            batch = _CFG["stem_fn"](quant_model, batch)
            x_list.append(batch.cpu())

    x = torch.cat(x_list, dim=0).to(DEVICE)

    for idx, (name, bb) in enumerate(tqdm(basic_blocks, desc="Block-wise Optimizing")):
        quant_convs = []
        for sub_name, sub_m in bb.named_modules():
            if isinstance(sub_m, QuantizedConv2d):
                quant_convs.append(sub_m)

        if len(quant_convs) == 0:
            with torch.no_grad():
                x = bb(x)
            continue

        block_input = x

        # 临时设为 capture 模式，计算 FP32 基准（仍用全量 x）
        for m in quant_convs:
            m._capture_mode = True
        with torch.no_grad():
            block_output_fp32 = bb(block_input)
        for m in quant_convs:
            m._capture_mode = False

        # Adam 优化只用子集
        if block_input.size(0) > BLOCKWISE_CALIB_NUM:
            indices = torch.randperm(block_input.size(0))[:BLOCKWISE_CALIB_NUM]
            block_input_subset = block_input[indices]
            block_output_fp32_subset = block_output_fp32[indices]
        else:
            block_input_subset = block_input
            block_output_fp32_subset = block_output_fp32

        # ---- [EXP-DS4B] 两阶段块重建（DS_MAIN + DS_PASS2）----
        _name_of = {id(mm): n for n, mm in bb.named_modules()}
        _ds_convs = [m for m in quant_convs if (_CFG["proj_token"] or "\0") in _name_of[id(m)]]
        if DS_MAIN and DS_PASS2 and len(_ds_convs) > 0 and len(quant_convs) > len(_ds_convs):
            main_ids = {id(m) for m in quant_convs if id(m) not in {id(d) for d in _ds_convs}}
            ds_ids = {id(d) for d in _ds_convs}
            print(f"  [{name}] two-pass: main({len(main_ids)}) then ds({len(ds_ids)})",
                  flush=True)
            # Pass A: ds 保持 FP 直通（capture=True, blockwise_calibrate 不触碰集合外）
            for d in _ds_convs:
                d._capture_mode = True
            blockwise_calibrate(bb, block_input_subset, block_output_fp32_subset,
                                active=main_ids)
            # Pass B: ds 专轮（主路此时已烘焙为硬权重, 即部署口径）
            blockwise_calibrate(bb, block_input_subset, block_output_fp32_subset,
                                active=ds_ids)
        else:
            blockwise_calibrate(bb, block_input_subset, block_output_fp32_subset)

        with torch.no_grad():
            y_check = bb(block_input)
            mse_val = F.mse_loss(y_check, block_output_fp32).item()
            # 相对 MSE: 末 block 绝对 MSE 偏大主要因继承上游输入量化噪声 +
            # 激活幅值逐层增大（MSE∝幅值²）, rel MSE 才是块间可比的指标
            rel_val = mse_val / (block_output_fp32.pow(2).mean().item() + 1e-12)
            print(f"  [{name}] MSE = {mse_val:.6f} (rel {rel_val:.2e})", flush=True)

        # 更新 x 为量化后的 block 输出（全量，用于下一层）
        with torch.no_grad():
            x = bb(block_input)

    # ============================================================
    # Step 4: 分 block 顺序优化所有 QuantizedConv2d 的 α_z
    # 逐个 conv 重新 forward block 捕获最新输入,
    # 确保每个 conv 的输入都基于前面 conv 已优化后的 α_z
    # ============================================================
    print(f"\n[Step 4] Sequential block-wise activation quantization ...", flush=True)
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    x = calib_data_all

    with torch.no_grad():
        x = _CFG["stem_fn"](quant_model, x)

    for idx, (name, bb) in enumerate(tqdm(basic_blocks, desc="Activating Blocks")):
        # 按顺序逐个优化 block 内的 QuantizedConv2d
        for sub_name, sub_m in bb.named_modules():
            if not isinstance(sub_m, QuantizedConv2d):
                continue

            # 重新 forward block，捕获当前 conv 的最新输入
            current_inp = [None]
            def make_hook(module, inputs, outputs):
                current_inp[0] = inputs[0].detach()

            handle = sub_m.register_forward_hook(make_hook)
            with torch.no_grad():
                _ = bb(x)
            handle.remove()

            if current_inp[0] is not None and not FIX_AZ:
                # [EXP-V9] FIX_AZ=1 时 α_z ≡ 1, 整段 Step 4 α_z 精化跳过
                alpha_z_opt = golden_section_search_act(current_inp[0], sub_m.bit, sub_m.z_max,
                                                        beta=1.0,
                                                        beta_z=sub_m.act_quant.beta_z,
                                                        symmetric=sub_m.act_quant.symmetric,
                                                        z_lo=getattr(sub_m, 'z_lo', None))
                sub_m.alpha_z = adam_optimize_alpha_z_act(
                    sub_m.origin, current_inp[0], alpha_init=alpha_z_opt,
                    z_max=sub_m.z_max, bit=sub_m.bit,
                    beta_z=sub_m.act_quant.beta_z,
                    symmetric=sub_m.act_quant.symmetric,
                    z_lo=getattr(sub_m, 'z_lo', None)
                )

        # 全部优化完后，更新 x 为当前 block 的量化输出（用于下一个 block）
        with torch.no_grad():
            x = bb(x)

    # ============================================================
    # ============================================================
    if BIAS_CORR:
        print(f"\n[BiasCorr] Collecting per-conv input means "
              f"(single quantized pass, own-error semantics)...", flush=True)
        _bc_mods = [(n, m) for n, m in quant_model.named_modules()
                    if isinstance(m, QuantizedConv2d) and m.z_max is not None]
        sums_q = {n: None for n, _ in _bc_mods}
        sums_r = {n: None for n, _ in _bc_mods}
        cnts = {n: 0 for n, _ in _bc_mods}

        def _hook_bc(n_, m_):
            def _h(module, inp, out):
                x = inp[0].detach()
                xd = m_.act_quant(x, m_.alpha_z, m_.z_max,
                                  getattr(m_, 'z_lo', None))
                sq = xd.sum(dim=(0, 2, 3))
                sr = x.sum(dim=(0, 2, 3))
                sums_q[n_] = sq if sums_q[n_] is None else sums_q[n_] + sq
                sums_r[n_] = sr if sums_r[n_] is None else sums_r[n_] + sr
                cnts[n_] += x.shape[0] * x.shape[2] * x.shape[3]
            return _h

        handles = [m.register_forward_hook(_hook_bc(n, m)) for n, m in _bc_mods]
        with torch.no_grad():
            for i in range(0, len(calib_data_all), BATCH_SIZE):
                quant_model(calib_data_all[i:i + BATCH_SIZE])
        for h in handles:
            h.remove()

        _stats = []
        with torch.no_grad():
            for n, m in _bc_mods:
                o = m.origin
                mq = sums_q[n] / cnts[n]
                mr = sums_r[n] / cnts[n]
                kq, dil = o.kernel_size, o.dilation
                Hk = (kq[0] - 1) * dil[0] + 1
                Wk = (kq[1] - 1) * dil[1] + 1
                Cin = o.weight.shape[1] * o.groups
                inq = mq.view(1, -1, 1, 1).expand(1, Cin, Hk, Wk)
                inr = mr.view(1, -1, 1, 1).expand(1, Cin, Hk, Wk)
                oq_ = F.conv2d(inq, o.weight.data, None, 1, 0, dil, o.groups)
                ofp = F.conv2d(inr, m.w_fp, None, 1, 0, dil, o.groups)
                corr = (oq_ - ofp).view(-1)
                o.bias.data -= corr
                _stats.append((n, corr.abs().mean().item(), corr.abs().max().item()))
        for n, mean_c, max_c in sorted(_stats, key=lambda t: -t[2])[:5]:
            print(f"[BiasCorr]   {n:34s} mean {mean_c:.3e}   max {max_c:.3e}",
                  flush=True)
        print(f"[BiasCorr] applied to {len(_stats)} convs: "
              f"mean |corr| = {sum(s[1] for s in _stats) / len(_stats):.3e}, "
              f"max |corr| = {max(s[2] for s in _stats):.3e}", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ============================================================
    # 评估
    # ============================================================
    quant_acc = evaluate(quant_model, val_loader, max_batches=VAL_MAX_BATCHES)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    print(f"\n[ASQuant {QUANT_DESC}] {MODEL_NAME} Top-1 Acc: {quant_acc:.2f}%", flush=True)
    if not SKIP_FP_EVAL:
        print(f"Accuracy Drop vs FP32: {fp32_acc - quant_acc:.2f}%", flush=True)
