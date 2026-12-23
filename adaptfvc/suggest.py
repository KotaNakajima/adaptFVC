# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Kota Nakajima
"""次に教師点を打つとよい画像を選ぶ（DL 補助が ON のときのプレビュー）。

RF と U-Net の判定が塊で食い違う画像を優先する。両方が植物とした画素だけを植物にするので、
食い違った所に本当の植物があれば見落としになる。葉の縁や葉と葉の間の細い食い違いは
U-Net の塗り広げで、教師点を打っても得るものが少ないため、画像を選ぶ計算では数えない。
画面には、食い違う画素を削らずにすべて表示する。
両方が同じように間違えた画像は食い違いに出ないので、無作為に選んだ画像も混ぜる。
"""

import random

import cv2
import numpy as np

from adaptfvc.core import load_image, predict_mask
from adaptfvc.dl import read_mask

N_DL_ONLY, N_RF_ONLY = 4, 3    # 10枚のうちの枚数。残りは無作為
MIN_PERCENT = 0.5              # 食い違いがこれより小さい画像は、食い違いの枠では選ばない
MAX_CANDIDATES = 400           # 枚数の多いフォルダでは、無作為に選んだこの枚数の中から探す
WORK_SIDE = 512                # 食い違いを測るときの長辺の上限(px)
CHUNK_PIXELS = 3_000_000
COLOR_DL_ONLY, COLOR_RF_ONLY = (255, 225, 0, 65), (0, 90, 255, 85)      # 青は暗い地面で見えにくいので黄より濃く


def clumps(mask):
    """細い部分を除き、塊だけを残す（画像を選ぶ計算用。形が変わるので表示には使わない）。太さの基準は長辺の約4%（128px の画像で 5px）"""
    k = max(3, int(round(max(mask.shape) * 0.02)) * 2 - 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel).astype(bool)


def disagreement(rf_mask, dl_mask):
    """(RF だけが植物とした画素, DL だけが植物とした画素)"""
    return rf_mask & ~dl_mask, dl_mask & ~rf_mask


def mark(overlay, rf_only, dl_only):
    """判定のオーバーレイ（PIL RGBA）に、食い違う画素を色で描き足す"""
    from PIL import Image
    a = np.array(overlay)
    a[rf_only], a[dl_only] = COLOR_RF_ONLY, COLOR_DL_ONLY
    return Image.fromarray(a)


def masks(paths, model, mask_dir=None, progress=None):
    """(画像, RF のマスク, DL のマスク, 有効画素) を順に返す。大きい画像は間引く。読めない画像は返さない。
    mask_dir が無ければ DL のマスクは None"""
    chunk, size = [], 0

    def flush():
        # 色ごとに1回だけ判定すればよいので、複数の画像をまとめて RF に渡す（1枚ずつより速く、結果は同じ）
        flat = predict_mask(np.concatenate([c[1].reshape(-1, 1, 3) for c in chunk]), model)[:, 0]
        at = 0
        for path, img, valid, dl_mask in chunk:
            n = valid.size
            yield path, flat[at:at + n].reshape(valid.shape) & valid, None if dl_mask is None else dl_mask & valid, valid
            at += n
        chunk.clear()

    for i, path in enumerate(paths, 1):
        try:
            img, valid = load_image(path)
            dl_mask = read_mask(mask_dir, path) if mask_dir else None
        except Exception:
            continue
        s = -(-max(img.shape[:2]) // WORK_SIDE)
        img = img[::s, ::s]
        valid = np.ones(img.shape[:2], bool) if valid is None else valid[::s, ::s]
        chunk.append((path, img, valid, None if dl_mask is None else dl_mask[::s, ::s]))
        size += valid.size
        if size >= CHUNK_PIXELS:
            yield from flush()
            size = 0
            if progress:
                progress(i, len(paths))
    if chunk:
        yield from flush()


def scores(paths, model, mask_dir, progress=None):
    """{画像: (RF だけの塊の割合%, DL だけの塊の割合%)}。読めない画像は含めない"""
    return {path: tuple(100.0 * np.count_nonzero(clumps(m)) / max(1, np.count_nonzero(valid))
                        for m in disagreement(rf, dl_mask))
            for path, rf, dl_mask, valid in masks(paths, model, mask_dir, progress)}


def suggest(paths, model, session, n=10, progress=None):
    """教師点を打つとよい画像を n 枚選ぶ。

    Returns:
        [(画像, 選んだ理由), ...]  DL だけの塊が多い順、RF だけの塊が多い順、無作為、の順
    """
    if len(paths) > MAX_CANDIDATES:
        paths = random.sample(paths, MAX_CANDIDATES)
    session.ensure_masks(paths, tick=(lambda k, _: progress(f"プレビュー: DL の判定 {k}/{len(paths)}")) if progress else None)
    s = scores(paths, model, session.mask_dir,
               (lambda k, total: progress(f"プレビュー: 食い違いを計算中 {k}/{total}")) if progress else None)
    picked = {}
    for col, count, label in ((1, N_DL_ONLY, "黄の塊（DLだけ植物）"), (0, N_RF_ONLY, "青の塊（RFだけ植物）")):
        rest = sorted((p for p in s if p not in picked and s[p][col] >= MIN_PERCENT), key=lambda p: -s[p][col])
        for p in rest[:min(count, n - len(picked))]:
            picked[p] = f"{label} {s[p][col]:.1f}%"
    others = [p for p in paths if p not in picked]
    for p in random.sample(others, min(n - len(picked), len(others))):
        picked[p] = "無作為"
    return list(picked.items())
