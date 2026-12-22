# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Kota Nakajima
"""DL 補助に要るファイルを dl_assets/ に作る（最初に1回だけ）。

    python adaptfvc_dl/prepare_assets.py --vegann <展開した VegAnn のフォルダ> --vgg <vgg16_bn の重み.pth>
    python adaptfvc_dl/prepare_assets.py --vegann <同上> --weights <学習済みの unet_vegann.pth>   （事前学習を省く）

作るもの: unet_vegann.pth（VegAnn で事前学習した U-Net）、vegann_replay.npz（追加学習に混ぜる切り抜き）
VegAnn: Madec et al. 2023, Scientific Data, doi:10.1038/s41597-023-02098-y（CC BY）。分割は TVT-split1 を使う。
"""

import argparse
import csv
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models import vgg16_bn

import net

N, SEED = net.CROP, net.SEED


class VegAnn:
    """全画像を GPU に置き、縮小率の違う切り抜きを作る"""

    def __init__(self, folder, dev):
        self.dev = dev
        table = next(p for p in Path(folder).rglob("*.csv") if (p.parent / "images").is_dir())
        with open(table, encoding="utf-8-sig") as f:
            head = f.readline()
            f.seek(0)
            rows = list(csv.DictReader(f, delimiter=";" if head.count(";") > head.count(",") else ","))
        split = np.array([r["TVT-split1"].strip().lower() for r in rows])
        names = [r["Name"].strip() for r in rows]
        root = table.parent
        X = np.stack([np.asarray(Image.open(root / "images" / n).convert("RGB")) for n in names])
        Y = np.stack([np.asarray(Image.open(root / "annotations" / n).convert("L")) > 127 for n in names])
        self.X, self.Y = torch.from_numpy(X).permute(0, 3, 1, 2).to(dev), torch.from_numpy(Y).to(dev)
        self.train = torch.from_numpy(np.flatnonzero(split != "test")).to(dev)
        self.test = torch.from_numpy(np.flatnonzero(split == "test")).to(dev)

    def crop(self, idx, c, size):
        oy, ox = torch.randint(0, 512 - c + 1, (2,)).tolist()
        x = self.X[idx][:, :, oy:oy + c, ox:ox + c].float() / 255
        y = self.Y[idx][:, oy:oy + c, ox:ox + c].float()[:, None]
        return F.interpolate(x, size=(size, size), mode="area"), F.interpolate(y, size=(size, size), mode="area")[:, 0]

    def batch(self, b):
        """向きや色を乱す前の切り抜き"""
        def pick(n):
            return self.train[torch.randint(len(self.train), (n,), device=self.dev)]
        if torch.rand(1) < .4:          # 4枚を並べ、512px を 64px まで縮める（上空からの細い葉に近づける）
            x, y = self.crop(pick(4 * b), int(torch.randint(320, 513, (1,))), N // 2)
            x = torch.cat([torch.cat([x[:b], x[b:2 * b]], -1), torch.cat([x[2 * b:3 * b], x[3 * b:]], -1)], -2)
            y = torch.cat([torch.cat([y[:b], y[b:2 * b]], -1), torch.cat([y[2 * b:3 * b], y[3 * b:]], -1)], -2)
            return x, y
        return self.crop(pick(b), int(torch.randint(160, 513, (1,))), N)


def pretrain(data, vgg, dev, iters=3000, b=32):      # VegAnn 約30周
    torch.manual_seed(SEED)
    t = time.time()
    v = vgg16_bn(weights=None)
    v.load_state_dict(torch.load(vgg, weights_only=True))
    model = net.UNet()
    src = iter(v.features.state_dict().values())
    for e in model.enc:
        e.load_state_dict({k: next(src) for k in e.state_dict()})
    model = model.to(dev, memory_format=torch.channels_last).train()
    dec = list(model.dec.parameters()) + list(model.out.parameters())
    opt = torch.optim.AdamW([{"params": model.enc.parameters(), "lr": 1e-4}, {"params": dec, "lr": 1e-3}],
                            weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1, (i + 1) / 300) * .5 * (1 + math.cos(math.pi * i / iters)))
    sc = torch.amp.GradScaler("cuda")
    for i in range(iters):
        x, y = net.flips(*data.batch(b))
        with net.amp(dev):
            o = model(net.photometric(x).contiguous(memory_format=torch.channels_last))
        loss = net.seg_loss(o.float(), y)
        opt.zero_grad(set_to_none=True)
        sc.scale(loss).backward()
        sc.step(opt)
        sc.update()
        sch.step()
        if not torch.isfinite(loss):
            raise SystemExit("loss が発散しました")
        if (i + 1) % 250 == 0:
            print(f"{i + 1}/{iters} loss {loss.item():.3f} {time.time() - t:.0f}s", flush=True)
    return model.eval()


def evaluate(model, data, dev):
    inter = union = 0
    err = []
    for k in range(0, len(data.test), 64):
        x, y = data.crop(data.test[k:k + 64], 512, N)
        p, y = net._probability(model, x, dev) > .5, y > .5
        inter, union = inter + (p & y).sum().item(), union + (p | y).sum().item()
        err.append((p.float().mean((1, 2)) - y.float().mean((1, 2))) * 100)
    err = torch.cat(err)
    print(f"VegAnn test ({N}px): IoU {inter / union:.3f}  FVC bias {err.mean():+.2f}  RMSE {(err ** 2).mean().sqrt():.2f} pt")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vegann", required=True)
    ap.add_argument("--vgg")
    ap.add_argument("--weights")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "dl_assets"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--replay", type=int, default=2400)
    a = ap.parse_args()
    if not (a.vgg or a.weights):
        ap.error("--vgg か --weights のどちらかが必要です")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = VegAnn(a.vegann, a.device)
    print(f"VegAnn train {len(data.train)} / test {len(data.test)}", flush=True)
    if a.weights:
        shutil.copyfile(a.weights, out / "unet_vegann.pth")
        model = net.UNet().to(a.device).eval()
        model.load_state_dict(torch.load(out / "unet_vegann.pth", weights_only=True))
    else:
        model = pretrain(data, a.vgg, a.device)
        torch.save(model.state_dict(), out / "unet_vegann.pth")
    evaluate(model, data, a.device)
    torch.manual_seed(SEED)
    parts = [data.batch(8) for _ in range(a.replay // 8)]
    x, y = (torch.cat([(p[i] * 255).round().byte() for p in parts]).cpu().numpy() for i in (0, 1))
    np.savez_compressed(out / "vegann_replay.npz", x=x, y=y)
    print(f"リプレイ {len(x)} 枚 → {out / 'vegann_replay.npz'}")


if __name__ == "__main__":
    main()
