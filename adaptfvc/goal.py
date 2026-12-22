# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Kota Nakajima
"""教師点をどこまで打てばよいかの目安（開始と完了の基準）。

開始: 5枚以上に、植物・土壌を 25 クリックずつ（1枚あたり 5 + 5 が目安）。
完了: 10枚以上に教師点があり、5枚以上足して学習し直しても、画像ごとの植被率が平均 1pt 未満しか動かない。
数字は、水稲の 20 m ドローン画像（5日分）で教師点を間引いて決めた。どちらも目安で、操作は止めない。
植被率が落ち着いたことを見るだけで、正しさは分からない（判定は推論表示で確かめる）。
"""

import json
import os
import random

import numpy as np

from adaptfvc.modelio import original_name
from adaptfvc.suggest import masks

START_IMAGES, START_CLICKS = 5, 25     # 枚数と、クラスごとのクリック数
DONE_IMAGES, STEP_IMAGES = 10, 5       # 完了に要る枚数と、動きを比べるときに足しておく枚数
DONE_CHANGE = 1.0                      # 植被率の動き (pt)
SAMPLE = 100                           # 動きを測る画像の枚数（フォルダごとに固定）
MAX_ENTRIES = 50


def start_shortage(n_images, n_plant, n_soil, total):
    """学習を始める目安までの不足 (枚, 植物, 土壌)。画像の少ないフォルダでは全画像でよい"""
    return (max(0, min(START_IMAGES, total) - n_images), max(0, START_CLICKS - n_plant), max(0, START_CLICKS - n_soil))


def sample(image_paths):
    """動きを測る画像。学習のたびに同じ画像で比べるため、seed を固定して選ぶ"""
    paths = sorted(image_paths)
    return sorted(random.Random(42).sample(paths, SAMPLE)) if len(paths) > SAMPLE else paths


def measure(paths, model, session=None):
    """{画像名: 植被率(%)}。大きい画像は間引いて測る。session: DL 補助を使うとき"""
    if session is not None:
        session.ensure_masks(paths)
    out = {}
    for path, rf, dl_mask, valid in masks(paths, model, session.mask_dir if session else None):
        mask = rf if dl_mask is None else rf & dl_mask
        out[original_name(path)] = 100.0 * np.count_nonzero(mask) / max(1, np.count_nonzero(valid))
    return out


class History:
    """学習ごとの {教師点の画像, 植被率}。フォルダの models/progress.json に残し、次に開いたときも続きから比べる"""

    def __init__(self, path):
        self.path, self.entries = path, []
        try:
            with open(path, encoding="utf-8") as f:
                self.entries = [e for e in json.load(f) if {"id", "dl", "images", "fvc"} <= set(e)]
        except (OSError, ValueError, TypeError):
            pass

    def find(self, fingerprint, dl):
        return next((e for e in reversed(self.entries) if e["id"] == fingerprint and e["dl"] == dl), None)

    def add(self, fingerprint, dl, images, fvc):
        self.entries = [e for e in self.entries if (e["id"], e["dl"]) != (fingerprint, dl)]
        self.entries.append({"id": fingerprint, "dl": dl, "images": sorted(images), "fvc": fvc})
        del self.entries[:-MAX_ENTRIES]
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(self.entries, f, ensure_ascii=False)
        os.replace(self.path + ".tmp", self.path)

    def change(self, entry):
        """5枚以上少ない教師点で最後に学習したときからの動き (足した枚数, 平均の動き pt)。比べる相手が無ければ None。
        教師点の画像が今の一部になっているものだけと比べる（別の教師点を読み込んだときは比べない）"""
        now = set(entry["images"])
        for e in reversed(self.entries[:self.entries.index(entry)]):
            old = set(e["images"])
            if e["dl"] == entry["dl"] and old <= now and len(now) - len(old) >= STEP_IMAGES and set(e["fvc"]) == set(entry["fvc"]):
                return len(now) - len(old), float(np.mean([abs(v - e["fvc"][k]) for k, v in entry["fvc"].items()]))
        return None
