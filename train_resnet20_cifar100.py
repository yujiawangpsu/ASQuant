#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_resnet20_cifar100.py — CIFAR-100 ResNet-20 共用 FP32 基准权重训练脚本
（PTQ 基线对比专用：BRECQ/QDrop/PD-Quant/AdaQuant/ASQuant 六方共用同一份 ckpt）

用法（本机 torch_env）：
    cd ~/OptREQuant
    python -u train_resnet20_cifar100.py --data ./cifar100 --out ./cifar100/resnet20_cifar100_fp32.pth \
        2>&1 | tee log_train_r20_c100.txt

冒烟自检（限批跑通流程，不产出有效权重）：
    python -u train_resnet20_cifar100.py --data ./cifar100 --smoke

设计口径（2026-11-16 定）：
  * 模型：CIFAR 风格 ResNet-20（3x3 stem 16ch，无 maxpool，三级 [16,32,64]×3 BasicBlock，
    downsample = 1x1 conv + BN，fc=100）。模块命名严格对齐 CalibTIP ResNet_cifar 与
    BRECQ 系移植类的键名（conv1/bn1/layerX.Y.{conv1,bn1,conv2,bn2,downsample.0/1}/fc），
    一份 state_dict 可直接灌入五套框架，无需逐键改名。
  * 训练：seed=42 全流程确定性（与 ImageNet 表同约定）；SGD momentum 0.9，wd 5e-4，
    lr 0.05 cosine，batch 128，200 epochs；增广 = RandomCrop(32,pad4)+HFlip。
    4090 上约 20–40 分钟。期望 FP32 top-1 ≈ 66–69%（社区同规格 ckpt 区间）。
  * 保存：--out 存「最优 epoch」的纯 state_dict（无 optimizer/包装键），并附
    resnet20_cifar100_fp32.meta.json 记录 FP 精度/epoch/超参，供口径注记引用。
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T

CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)


# ---------------- 模型（命名对齐 CalibTIP / BRECQ 系移植类） ----------------
def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)


class BasicBlock(nn.Module):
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

    def __init__(self, block=BasicBlock, depth=20, width=(16, 32, 64), num_classes=100):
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
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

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


# ---------------- 数据 ----------------
def build_loaders(root, batch_size, workers):
    tf_train = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])
    tf_test = T.Compose([
        T.ToTensor(),
        T.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])
    g = torch.Generator()
    g.manual_seed(42)
    train_set = torchvision.datasets.CIFAR100(root, train=True, download=True, transform=tf_train)
    test_set = torchvision.datasets.CIFAR100(root, train=False, download=True, transform=tf_test)
    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=workers,
        pin_memory=True, drop_last=True, generator=g, worker_init_fn=lambda wid: np.random.seed(42 + wid))
    test_loader = torch.utils.data.DataLoader(
        test_set, batch_size=512, shuffle=False, num_workers=workers, pin_memory=True)
    return train_loader, test_loader


@torch.no_grad()
def evaluate(model, loader, device, limit_batches=0):
    model.eval()
    correct1 = correct5 = total = 0
    for i, (x, y) in enumerate(loader):
        if limit_batches and i >= limit_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        _, top5 = logits.topk(5, dim=1)
        correct5 += (top5 == y.unsqueeze(1)).any(1).sum().item()
        correct1 += (logits.argmax(1) == y).sum().item()
        total += y.numel()
    return 100.0 * correct1 / total, 100.0 * correct5 / total


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='/home/xd/OptREQuant/cifar100')
    p.add_argument('--out', default='/home/xd/OptREQuant/cifar100/resnet20_cifar100_fp32.pth')
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--lr', type=float, default=0.05)
    p.add_argument('--wd', type=float, default=5e-4)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--smoke', action='store_true', help='限批自检（1 epoch × 20 batch）')
    args = p.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    train_loader, test_loader = build_loaders(args.data, args.batch_size, args.workers)
    model = ResNetCifar(depth=20, num_classes=100).to(device)
    n_params = sum(q.numel() for q in model.parameters())
    print(f'[init] ResNet-20 CIFAR-100, params={n_params/1e6:.3f}M, device={device}', flush=True)

    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd)
    epochs = 1 if args.smoke else args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()
    lim = 20 if args.smoke else 0

    best_acc = 0.0
    best_epoch = -1
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        run_loss = seen = 0
        for i, (x, y) in enumerate(train_loader):
            if lim and i >= lim:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            run_loss += loss.item() * y.numel()
            seen += y.numel()
        sched.step()
        acc1, acc5 = evaluate(model, test_loader, device, limit_batches=lim)
        mark = ''
        if acc1 > best_acc:
            best_acc, best_epoch = acc1, ep
            if not args.smoke:
                torch.save(model.state_dict(), args.out)
            mark = '  *best*'
        print(f'[ep {ep+1:3d}/{epochs}] loss={run_loss/seen:.4f} test@1={acc1:.2f} test@5={acc5:.2f} '
              f'lr={sched.get_last_lr()[0]:.4f}{mark}', flush=True)

    if args.smoke:
        print('[smoke] 流程跑通（未保存权重）', flush=True)
        return

    meta = {
        'arch': 'resnet20_cifar (6n+2, n=3, width 16/32/64, conv1x1+BN downsample)',
        'dataset': 'CIFAR-100 (torchvision, 50k train / 10k test)',
        'fp32_top1': round(best_acc, 3),
        'best_epoch_1based': best_epoch + 1,
        'recipe': f'seed42 SGD mom0.9 wd{args.wd} lr{args.lr} cosine bs{args.batch_size} ep{args.epochs}',
        'minutes': round((time.time() - t0) / 60, 1),
    }
    with open(os.path.splitext(args.out)[0] + '.meta.json', 'w') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f'[done] best FP32 top-1 = {best_acc:.2f} @ epoch {best_epoch+1}, ckpt -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
