# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Kota Nakajima
"""DL 補助の計算部（U-Net）。PyTorch のある Python で動かす。アプリ本体からは import しない。

教師点のある画素だけの損失で、VegAnn で事前学習した U-Net を追加学習する。VegAnn の切り抜き（リプレイ）を
毎回混ぜて、少ない点への合わせすぎを抑える。BatchNorm の統計は事前学習のまま動かさない。
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vgg16_bn

CROP = 128             # 追加学習の切り抜き(px)。事前学習と同じ大きさ
TILE, MARGIN = 256, 32  # 推論のタイル(px)と、つなぎ目を捨てるための重なり
ITERS, SEED = 400, 42
MAX_CROPS = 16         # 1回の更新に入れる教師画像の切り抜き数
GRAY = 128             # 無効画素（透明）を塗る値


class Cancelled(Exception):
    pass


def _block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class UNet(nn.Module):
    """エンコーダは VGG16-BN。細い葉のために内部で2倍に拡大する。入力の縦横は 16 の倍数"""

    def __init__(self):
        super().__init__()
        f = vgg16_bn(weights=None).features          # weights=None: 重みを取りに行かない
        cut = [0, 6, 13, 23, 33, 43]
        self.enc = nn.ModuleList(f[a:b] for a, b in zip(cut, cut[1:]))
        self.dec = nn.ModuleList([_block(512 + 512, 256), _block(256 + 256, 128), _block(128 + 128, 64),
                                  _block(64 + 64, 32)])
        self.out = nn.Conv2d(32, 1, 1)
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):                            # x: RGB 0-1 → logit（入力と同じ縦横）
        x = F.interpolate((x - self.mean) / self.std, scale_factor=2, mode="bicubic", align_corners=False)
        s = []
        for e in self.enc:
            x = e(x)
            s.append(x)
        for d, k in zip(self.dec, s[-2::-1]):
            x = d(torch.cat([F.interpolate(x, size=k.shape[-2:], mode="bilinear", align_corners=False), k], 1))
        return F.avg_pool2d(self.out(x), 2)[:, 0]


def photometric(x, strong=True):
    """露出・ホワイトバランス・彩度・シャープさ・葉の光りを乱す"""
    n, k, dev = len(x), 1.0 if strong else .35, x.device

    def u(a, b):
        return torch.rand(n, 1, 1, 1, device=dev) * (b - a) + a
    lin = x.clamp(0, 1) ** 2.2
    lin = lin * torch.exp(u(-.7, 1.0) * k) * torch.exp((torch.rand(n, 3, 1, 1, device=dev) - .5) * .6 * k)
    x = lin.clamp(0, 1) ** (1 / 2.2)
    g = x.mean(1, keepdim=True)
    x = g + (x - g) * (1 + u(-.5, .4) * k)
    field = F.interpolate(torch.rand(n, 1, 24, 24, device=dev), size=x.shape[-2:], mode="bicubic", align_corners=False)
    shine = ((field - .6) * 6).clamp(0, 1) * ((g - .45) * 4).clamp(0, 1) * (torch.rand(n, 1, 1, 1, device=dev) < .5 * k)
    x = x + (g.clamp(min=.85) - x) * shine * .9
    blur = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), 3, 1)
    x = x + (x - blur) * u(-.5, 1.5) * k
    return (x + torch.randn_like(x) * .015 * k).clamp(0, 1)


def flips(x, y):
    r = int(torch.randint(4, (1,)))
    x, y = torch.rot90(x, r, (-2, -1)), torch.rot90(y, r, (-2, -1))
    return (x.flip(-1), y.flip(-1)) if torch.rand(1) < .5 else (x, y)


def seg_loss(o, y):
    p = torch.sigmoid(o)
    dice = 1 - (2 * (p * y).sum((1, 2)) + 1) / (p.sum((1, 2)) + y.sum((1, 2)) + 1)
    return F.binary_cross_entropy_with_logits(o, y) + .5 * dice.mean()


def amp(dev):
    return torch.autocast(torch.device(dev).type, dtype=torch.float16)


def to_tensor(rgb, dev):                             # (N,H,W,3) uint8 → (N,3,H,W) 0-1
    return torch.from_numpy(np.ascontiguousarray(rgb)).to(dev).permute(0, 3, 1, 2).float() / 255


def training_crops(images, points):
    """教師点を含む CROP 四方の切り抜きと、その画素の正解（-1=点なし, 0=土, 1=植物）を作る。

    images: [RGB uint8 (H,W,3)], points: [int 配列 (n,3) = y, x, 植物なら1]
    どの点もちょうど1つの切り抜きに入る（画像を升目に区切る。端では升目を内側へずらす）。
    """
    X, T = [], []
    for rgb, pts in zip(images, points):
        h, w = rgb.shape[:2]
        rgb = np.pad(rgb, ((0, max(0, CROP - h)), (0, max(0, CROP - w)), (0, 0)), constant_values=GRAY)
        H, W = rgb.shape[:2]
        for cy, cx in sorted({(int(y) // CROP, int(x) // CROP) for y, x, _ in pts}):
            y0, x0 = min(cy * CROP, H - CROP), min(cx * CROP, W - CROP)
            t = np.full((CROP, CROP), -1, np.float32)
            for y, x, c in pts:
                if y // CROP == cy and x // CROP == cx:
                    t[y - y0, x - x0] = c
            X.append(rgb[y0:y0 + CROP, x0:x0 + CROP])
            T.append(t)
    return np.stack(X), np.stack(T)


def tune(base_state, images, points, replay, dev, progress=None, cancelled=lambda: False):
    """教師点だけで追加学習した U-Net を返す"""
    torch.manual_seed(SEED)
    X, T = training_crops(images, points)
    X, T = to_tensor(X, dev), torch.from_numpy(T).to(dev)
    rx, ry = replay
    npos, nneg = (T == 1).sum().clamp(min=1), (T == 0).sum().clamp(min=1)
    model = UNet().to(dev)
    model.load_state_dict(base_state)
    dec = list(model.dec.parameters()) + list(model.out.parameters())
    opt = torch.optim.AdamW([{"params": model.enc.parameters(), "lr": 2e-5}, {"params": dec, "lr": 2e-4}],
                            weight_decay=1e-2)
    # 学習率は最後に 0 まで下げる。一定のままだと、止めた瞬間の乱数の違いだけで植被率が数 pt 動く
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: .5 * (1 + math.cos(math.pi * k / ITERS)))
    sc = torch.amp.GradScaler(torch.device(dev).type)
    model.eval()
    for i in range(ITERS):
        if cancelled():
            raise Cancelled
        if len(X) > MAX_CROPS:                       # 多いときは毎回選び直す。クラスの重みは選んだ分の比に戻す
            pick = torch.randperm(len(X), device=dev)[:MAX_CROPS]
            x, t, scale = X[pick], T[pick], len(X) / MAX_CROPS
        else:
            x, t, scale = X, T, 1.0
        x, t = flips(x, t)
        x = photometric(x, strong=False)
        j = torch.randint(len(rx), (8,), device=dev)
        vx, vy = flips(rx[j].float() / 255, ry[j].float() / 255)
        vx = photometric(vx)
        with amp(dev):
            o = model(torch.cat([x, vx]))
        o = o.float()
        loss_px = F.binary_cross_entropy_with_logits(o[:len(x)], t.clamp(min=0), reduction="none")
        loss = (.5 * scale * (loss_px[t == 1].sum() / npos + loss_px[t == 0].sum() / nneg)
                + .5 * seg_loss(o[len(x):], vy))
        opt.zero_grad(set_to_none=True)
        sc.scale(loss).backward()
        sc.step(opt)
        sc.update()
        sch.step()
        if progress and (i + 1) % 10 == 0:
            progress(i + 1, ITERS)
    if not torch.isfinite(loss):
        raise RuntimeError("追加学習が発散しました")
    return model


@torch.no_grad()
def _probability(model, x, dev):
    """向きを8通りに変えて平均する"""
    p = 0
    for r in range(4):
        for f in (False, True):
            z = torch.rot90(x, r, (-2, -1))
            z = z.flip(-1) if f else z
            with amp(dev):
                q = torch.sigmoid(model(z)).float()
            q = q.flip(-1) if f else q
            p = p + torch.rot90(q, -r, (-2, -1)) / 8
    return p


def _starts(n):
    if n <= TILE:
        return [0]
    s = list(range(0, n - TILE, TILE - 2 * MARGIN))
    return s + [n - TILE]


def predict_mask(model, rgb, dev, batch=8):
    """1枚のマスク (H,W) bool。TILE より大きい画像は重ねながら分割し、端の MARGIN は捨てる"""
    h, w = rgb.shape[:2]
    H, W = (n + (-n) % 16 if n <= TILE else n for n in (h, w))
    if (H, W) != (h, w):
        # 縁の反射で埋める。reflect は元の大きさ未満しか足せないので、小さすぎる画像は端の画素で埋める
        mode = "reflect" if min(h, w) > 16 else "edge"
        rgb = np.pad(rgb, ((0, H - h), (0, W - w), (0, 0)), mode=mode)
    th, tw = min(H, TILE), min(W, TILE)
    pos = [(y, x) for y in _starts(H) for x in _starts(W)]
    out = np.zeros((H, W), bool)
    for k in range(0, len(pos), batch):
        part = pos[k:k + batch]
        m = (_probability(model, to_tensor(np.stack([rgb[y:y + th, x:x + tw] for y, x in part]), dev), dev) > .5)
        for (y, x), q in zip(part, m.cpu().numpy()):
            a, b = (MARGIN if y else 0), (th - MARGIN if y + th < H else th)
            c, d = (MARGIN if x else 0), (tw - MARGIN if x + tw < W else tw)
            out[y + a:y + b, x + c:x + d] = q[a:b, c:d]
    return out[:h, :w]
