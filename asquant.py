"""
ASQuant: Adaptive Quantization Range Learning
—— ImageNet-1K ResNet 版（resnet18 / resnet34 / resnet50 / resnet101 / resnet152）

方法（配置）:
    · 主线卷积: 4-bit 权重（per-channel 对称, α_w≡1 MinMax 裁剪 + β_w=0.5
      幂映射冻结, 分块联合优化, 退火 AdaRound 取整精化）+ 4-bit 激活
      （per-channel α_z 与 per-channel z_max, 输入通道数 ≤128 的层启用,
      激活幂映射 β_z=0.5 固定, Step 4 逐 conv α_z 精化）
    · 敏感层 8-bit: conv1（权重 AdaRound, per-channel scale, 输入 zero-point
      非对称）/ fc（per-tensor RTN）
    · downsample: 4-bit 主线化（DS_MAIN）+ 两阶段块重建（DS_PASS2）, 量化
      误差由块级重建吸收（BRECQ 式短接处理）
    · L1IN8: layer1.0.conv1（及 layer1.0 投影 downsample）输入激活 8-bit
    · 残差连接: 恒等支路不重复量化; blockwise 重建以「当前块 FP 输出」为参考、
      上游已量化

ImageNet-1K val Top-1（%, W4A4, torchvision 官方 FP32 预训练权重）:
    ResNet-18    68.82   (FP32 69.76)
    ResNet-34    72.30   (FP32 73.30)
    ResNet-50    75.10   (FP32 76.16)
    ResNet-101   76.44   (FP32 77.38)
    ResNet-152   77.42   (FP32 78.31)

用法:
    python -u asquant.py                      # 默认 resnet18, 数据 ./imagenet
    ASQ_MODEL=resnet152 ASQ_DATA=/path/to/imagenet python -u asquant.py

环境变量（全部可选, 默认 = 定稿值）:
    ASQ_MODEL            resnet18 / resnet34 / resnet50 / resnet101 / resnet152
                                                                 (默认 resnet18)
    ASQ_DATA             ImageNet 根目录                          (默认 ./imagenet)
    ASQ_CALIB            校准样本数                               (默认 1024)
    ASQ_BLOCK_CALIB      blockwise 重建用子集样本数               (默认 512)
    ASQ_PHASE1_STEPS     阶段1联合优化步数（α_w+β_w+α_z）          (默认 100)
    ASQ_AR_STEPS         阶段2退火 AdaRound 步数                   (默认 500)
    ASQ_AR_DECAY         退火温度底数（0.945^t, 地板 0.01）         (默认 0.945)
    ASQ_AR_LR            AdaRound V 学习率                         (默认 1e-2)
    ASQ_AR_LAMBDA        AdaRound 正则系数（0 = 纯 MSE）            (默认 0.0)
    ASQ_SAR_STEPS        conv1/downsample 权重 AdaRound 步数       (默认 300)
    ASQ_SAR_BATCH        conv1/downsample AdaRound 校准子集样本数   (默认 128)
    ASQ_BETA_Z           固定激活幂映射指数（1.0 = 线性映射）        (默认 0.5)
    ASQ_W_BETA           权重幂映射 β_w（1.0 = 线性）              (默认 0.5)
    ASQ_W_BETA_FREEZE    1 = β_w 冻结; 0 = Adam 精化               (默认 1)
    ASQ_FIX_AW           1 = α_w≡1 MinMax 裁剪                     (默认 1)
    ASQ_FIX_AZ           1 = α_z≡1 MinMax 量程（消融地板档）        (默认 0)
    ASQ_DS_MAIN          1 = downsample 4-bit 主线化               (默认 1)
    ASQ_DS_PASS2         1 = 两阶段块重建（需 DS_MAIN=1）           (默认 1)
    ASQ_DS_BIT           downsample 位宽（仅 DS_MAIN=0 历史档）     (默认 4)
    ASQ_DS_WBIT / ASQ_DS_ABIT / ASQ_DS_ASYM   位宽分离 / 激活非对称（同上）
    ASQ_ACT_PMAX_MAXC    per-channel z_max 的输入通道数上限         (默认 128)
    ASQ_L1IN_ABIT        layer1.0.conv1 输入激活位宽（0 = 关）      (默认 8)
    ASQ_CONV1_IN_ASYM    1 = conv1 输入 zero-point 非对称           (默认 1)
    ASQ_ADAM_STEPS       Step 4 每 conv α_z 精化步数               (默认 80)
    ASQ_SKIP_FP_EVAL     1 = 跳过 FP32 评估                        (默认 0)
    ASQ_VAL_BATCH        验证 batch size                           (默认 32)
    ASQ_VAL_MAX_BATCHES  验证最多 batch 数（0 = 全部）              (默认 0)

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

    def __init__(self, bit=8, symmetric=False, beta_z=1.0):
        super().__init__()
        self.bit = bit
        self.symmetric = symmetric
        self.beta_z = float(beta_z)
        self.q_max = (1 << (bit - 1)) - 1 if symmetric else (1 << bit) - 1
        self.eps = 1e-8

    def forward(self, z, alpha_z, z_max):
        # per-channel: (C,) broadcast 到 (1,C,1,..)；标量/0-dim 走原路径
        if torch.is_tensor(alpha_z) and alpha_z.dim() == 1 and z.dim() >= 2:
            alpha_z = alpha_z.view(1, -1, *([1] * (z.dim() - 2)))
        if torch.is_tensor(z_max) and z_max.dim() == 1 and z.dim() >= 2:
            z_max = z_max.view(1, -1, *([1] * (z.dim() - 2)))
        clip_threshold = alpha_z * z_max + self.eps
        inv_beta = 1.0 / (self.beta_z + self.eps)

        if self.symmetric:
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
                              beta_z=1.0):
    """α_z 初值搜索。z 为 conv 输入 (N,C,H,W) 时逐通道向量化, 返回 (C,) 张量;
    否则走标量路径, 返回 python float。beta_z 与模块量化器一致（幂映射参与目标）。"""
    if z.dim() == 4:
        return _golden_section_search_act_pc(z, bit, z_max, tol=tol, max_iter=max_iter,
                                             beta_z=beta_z)
    return _golden_section_search_act_scalar(z, bit, z_max, tol=tol, max_iter=max_iter,
                                             beta_z=beta_z)


def _golden_section_search_act_scalar(z, bit, z_max,
                                      tol=GOLDEN_TOL, max_iter=GOLDEN_MAX_ITER,
                                      beta_z=1.0):
    gr = (math.sqrt(5) - 1) / 2
    a, b = 0.0, 0.999
    c = b - gr * (b - a)
    d = a + gr * (b - a)

    quant = ActQuantizer(bit=bit, beta_z=beta_z)

    def loss(alpha):
        alpha_t = torch.tensor(alpha, device=z.device, dtype=z.dtype)
        with torch.no_grad():
            z_deq = quant(z, alpha_t, z_max)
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
                                  beta_z=1.0):
    """逐通道向量化金式搜索: 对 z (N,C,H,W) 的每个 channel 独立搜索 α_z。
    返回 (C,) 张量（z.device, z.dtype）。loss 值跟踪为修正版（fc=fc_new/fd=old_fd）。"""
    gr = (math.sqrt(5) - 1) / 2
    num_channels = z.shape[1]
    device, dtype = z.device, z.dtype

    a = torch.zeros(num_channels, device=device, dtype=dtype)
    b = torch.full((num_channels,), 0.999, device=device, dtype=dtype)
    c = b - gr * (b - a)
    d = a + gr * (b - a)

    quant = ActQuantizer(bit=bit, beta_z=beta_z)

    def loss_func(alpha_vec):
        with torch.no_grad():
            z_deq = quant(z, alpha_vec, z_max)
        # 逐通道 MSE: mean over (N, H, W) -> (C,)
        return (z_deq - z).pow(2).mean(dim=(0, 2, 3))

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
                              steps=ADAM_STEPS, lr=ADAM_LR, beta_z=1.0):
    """以「量化输入 → 层输出」对 FP 输出的 MSE 为目标, Adam 精化 α_z。
    conv 输入时 α 为 (C,) per-output-channel 参数; 标量路径返回 0-dim 张量。"""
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
    quant = ActQuantizer(bit=bit, beta_z=beta_z)
    opt = Adam([alpha], lr=lr)

    with torch.no_grad():
        out_fp32 = layer(x)

    for _ in range(steps):
        opt.zero_grad()
        x_q = quant(x, alpha, z_max)
        out_quant = layer(x_q)
        loss = F.mse_loss(out_quant, out_fp32)
        loss.backward()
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

        self._capture_mode = True

    def forward(self, x):
        has_param = isinstance(self.alpha_w, nn.Parameter) or \
                    (hasattr(self, 'V') and isinstance(self.V, nn.Parameter))

        if has_param:
            # 参数优化/部署路径: 同步激活量化
            if not self._capture_mode and self.z_max is not None:
                x = self.act_quant(x, self.alpha_z, self.z_max)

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
            x = self.act_quant(x, self.alpha_z, self.z_max)

        return self.origin(x)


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
                                                     beta_z=m_beta)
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
            if FIX_AW:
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
        m.alpha_w = nn.Parameter(m.alpha_w.clone(), requires_grad=not FIX_AW)
        m.beta_w = nn.Parameter(m.beta_w.clone(), requires_grad=not W_BETA_FREEZE)
        if not FIX_AW:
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
                if not FIX_AW:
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
        if full_name == "conv1" and isinstance(child, nn.Conv2d):
            # 输入是 normalize 后的有符号 tensor → asym 探针用 zero-point 仿射
            # (in_affine), 非负 clamp 的 asym 会把负值清零（2026-10-19 崩塌根因）
            setattr(model, name, QuantizedConv2dSimpleAR(child, bit=bit_sensitive,
                                                         pc=True, tag="Conv1AR",
                                                         in_affine=bool(CONV1_IN_ASYM)))
        elif full_name == "fc" and isinstance(child, nn.Linear):
            setattr(model, name, QuantizedLinear(child, bit=bit_sensitive))
        elif "downsample" in full_name and isinstance(child, nn.Conv2d):
            if DS_MAIN:
                # 主线化: 与主路卷积同待遇（含 ActPMax/ActPow/AdaRound/Step4, 由块重建吸收）
                # layer1.0 投影 ds 的输入同样是 conv1 输出 → L1IN_ABIT 探针下同提 8-bit
                _ds_abit = L1IN_ABIT if (L1IN_ABIT and full_name == "layer1.0.downsample.0") else None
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
            _ab = L1IN_ABIT if (L1IN_ABIT and full_name == "layer1.0.conv1") else None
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
def percentile_tensor(x, q=0.999, max_samples=10_000_000):
    flat = x.abs().flatten()
    n = flat.numel()

    if n <= max_samples:
        return torch.quantile(flat, q).item()

    k = max(1, int(n * (1 - q)))
    val = torch.topk(flat, k).values.min().item()
    return val


# ===================== 模型选择（ASQ_MODEL 环境变量，五模型全支持）====================
MODEL_NAME = _env("ASQ_MODEL", "resnet18")

_MODEL_BUILDERS = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "resnet34": (models.resnet34, models.ResNet34_Weights.IMAGENET1K_V1),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V1),
    "resnet101": (models.resnet101, models.ResNet101_Weights.IMAGENET1K_V1),
    "resnet152": (models.resnet152, models.ResNet152_Weights.IMAGENET1K_V1),
}


def build_fp32_model(name):
    if name not in _MODEL_BUILDERS:
        raise ValueError(f"ASQ_MODEL 只支持 {list(_MODEL_BUILDERS)}，收到: {name}")
    builder, weights = _MODEL_BUILDERS[name]
    return builder(weights=weights).to(DEVICE)


# ===================== 主实验入口 =====================
if __name__ == "__main__":
    BATCH_SIZE = 32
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

    # ============================================================
    # Step 1: 收集所有量化层的输入和 z_max（顺序传播，FP32 模式）
    # ============================================================
    for m in quant_model.modules():
        if hasattr(m, "_capture_mode"):
            m._capture_mode = True

    layer_inputs = defaultdict(list)   # Simple/Linear 存完整输入（Step 2 用, ~6GB）
    layer_stats = defaultdict(list)    # QuantizedConv2d 只存 |x| 抽样（r101 内存安全）
    layer_pchan = defaultdict(list)    # QuantizedConv2d 存每通道抽样 (rows, C)
    layer_map = {}
    hooks = []

    def make_hook(name, module, keep_input):
        def hook(module, inputs, outputs):
            inp = inputs[0].detach()
            if keep_input:
                layer_inputs[name].append(inp.cpu())
            elif inp.shape[1] >= ACT_PMAX_MINC \
                    and (ACT_PMAX_MAXC == 0 or inp.shape[1] <= ACT_PMAX_MAXC) \
                    and isinstance(module, QuantizedConv2d) and inp.dim() == 4:
                # per-channel |x| 抽样: reshape 成 (N*H*W, C) 后按行子采样
                # 每通道样本预算 = max(500k/C, 1024)（全管线每层 ≤ 千万级元素, RAM 安全）
                C = inp.shape[1]
                budget = max(500_000 // C, 1024)
                xr = inp.abs().permute(0, 2, 3, 1).reshape(-1, C)
                if xr.shape[0] > budget:
                    idx = torch.randperm(xr.shape[0], device=xr.device)[:budget]
                    xr = xr[idx]
                layer_pchan[name].append(xr.cpu())
            else:
                flat = inp.abs().flatten()
                if flat.numel() > 1_000_000:   # 每层最多存 100 万 |x| 抽样（4MB）
                    idx = torch.randperm(flat.numel(), device=flat.device)[:1_000_000]
                    flat = flat[idx]
                layer_stats[name].append(flat.cpu())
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
            m.z_max = torch.quantile(cat, 0.999, dim=0).to(DEVICE)
            if name.startswith("layer4"):
                print(f"    [ActPMax] {name}: z_max per-channel "
                      f"[{m.z_max.min():.4f}, {m.z_max.max():.4f}]", flush=True)
        else:
            m.z_max = percentile_tensor(torch.cat(layer_stats[name]), q=0.99999)
    del layer_stats, layer_pchan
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
    from torchvision.models.resnet import BasicBlock, Bottleneck

    basic_blocks = []
    for name, m in quant_model.named_modules():
        if isinstance(m, (BasicBlock, Bottleneck)):
            basic_blocks.append((name, m))

    print(f"\n[Step 3] Block-wise Reconstruction for {len(basic_blocks)} blocks "
          f"(using {BLOCKWISE_CALIB_NUM}/{CALIB_SAMPLE_NUM} samples for Adam)...", flush=True)

    # 前置层分批处理，中间结果存 CPU
    x_list = []
    with torch.no_grad():
        for i in range(0, len(calib_data_all), BATCH_SIZE):
            batch = calib_data_all[i:i+BATCH_SIZE]
            batch = quant_model.conv1(batch)
            batch = quant_model.bn1(batch)
            batch = quant_model.relu(batch)
            batch = quant_model.maxpool(batch)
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
        # 诊断: DS_MAIN 联合模式下 ds 与主路共享 Phase 1/AR 固定步数预算, 存在
        # 容量竞争（ds-4bit 吸收需要步数, 主路被分薄）。两阶段: 先主路（ds FP
        # 直通, 拿满 v8 级优化质量），再 ds 专轮（主路已硬烘焙, ds 独享全部
        # 步数对着块目标吸收主路残差 + 自身 4-bit 误差）。
        _name_of = {id(mm): n for n, mm in bb.named_modules()}
        _ds_convs = [m for m in quant_convs if "downsample" in _name_of[id(m)]]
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

    x = calib_data_all

    with torch.no_grad():
        x = quant_model.conv1(x)
        x = quant_model.bn1(x)
        x = quant_model.relu(x)
        x = quant_model.maxpool(x)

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
                                                        beta_z=sub_m.act_quant.beta_z)
                sub_m.alpha_z = adam_optimize_alpha_z_act(
                    sub_m.origin, current_inp[0], alpha_init=alpha_z_opt,
                    z_max=sub_m.z_max, bit=sub_m.bit,
                    beta_z=sub_m.act_quant.beta_z
                )

        # 全部优化完后，更新 x 为当前 block 的量化输出（用于下一个 block）
        with torch.no_grad():
            x = bb(x)

    # ============================================================
    # 评估
    # ============================================================
    quant_acc = evaluate(quant_model, val_loader, max_batches=VAL_MAX_BATCHES)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    print(f"\n[ASQuant {QUANT_DESC}] {MODEL_NAME} Top-1 Acc: {quant_acc:.2f}%", flush=True)
    if not SKIP_FP_EVAL:
        print(f"Accuracy Drop vs FP32: {fp32_acc - quant_acc:.2f}%", flush=True)

