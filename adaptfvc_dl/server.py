# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Kota Nakajima
"""DL 補助のプロセス。アプリ（adaptfvc/dl.py）が子プロセスとして起動し、標準入出力の JSON 行でやり取りする。

ネットワークは使わない。アプリが終わると標準入力が閉じるので、自分も終わる。

受け取る行（id はアプリが付ける通し番号）:
    {"id", "cmd": "train", "images": [{"path", "points": [[nx, ny, 植物なら1], ...]}], "save", "meta"}
    {"id", "cmd": "predict", "weights", "model_id", "images": [画像のパス], "out": [書き出すマスクのパス]}
    {"id", "cmd": "cancel", "target": 取り消す id}
返す行: {"id", "done", "total"} を何度か、最後に {"id", "ok": true/false, ...}
"""

import argparse
import json
import os
import queue
import sys
import threading
import traceback

import numpy as np
from PIL import Image

import net
import torch

ALPHA_VALID_THRESHOLD = 128


def read_rgb(path):
    """adaptfvc.core.load_image と同じ読み方（こちらの Python には OpenCV が無いことがあるため別に持つ）"""
    with Image.open(path) as im:
        im.load()
        if im.mode in ("I;16", "I;16B", "I;16L", "I"):
            a = np.asarray(im).astype(np.float32)
            if a.max() > 255:
                a = a * (255.0 / 65535.0)
            return np.repeat(np.clip(a, 0, 255).astype(np.uint8)[..., None], 3, 2), None
        if im.mode in ("RGBA", "LA", "PA", "RGBa") or (im.mode == "P" and "transparency" in im.info):
            a = np.asarray(im.convert("RGBA"))
            valid = a[..., 3] >= ALPHA_VALID_THRESHOLD
            return np.where(valid[..., None], a[..., :3], np.uint8(net.GRAY)), valid
        return np.asarray(im.convert("RGB")), None


def save_atomic(path, write):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        write(f)
    os.replace(tmp, path)


def load_weights(path):
    """重み (.npz) を (state_dict, meta) で返す"""
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["__meta__"]))
        state = {k: torch.from_numpy(z[k]) for k in z.files if k != "__meta__"}
    return {k: v.float() if v.is_floating_point() else v for k, v in state.items()}, meta


class Server:
    def __init__(self, assets, device, send):
        self.assets, self.dev, self.send = assets, device, send
        self.cancelled = set()
        self.model, self.model_id = None, None
        self.base = self.replay = None

    def progress(self, rid):
        return lambda done, total: self.send({"id": rid, "done": done, "total": total})

    def use(self, path, model_id):
        if self.model_id == model_id:
            return
        state, meta = load_weights(path)
        if meta["model_id"] != model_id:
            raise RuntimeError("DL の重みファイルが、学習したときのものと入れ替わっています")
        model = net.UNet().to(self.dev)
        model.load_state_dict(state)
        self.model, self.model_id = model.eval(), model_id

    def train(self, r):
        if self.base is None:
            self.base = torch.load(os.path.join(self.assets, "unet_vegann.pth"), weights_only=True, map_location="cpu")
            with np.load(os.path.join(self.assets, "vegann_replay.npz"), allow_pickle=False) as z:
                self.replay = torch.from_numpy(z["x"]).to(self.dev), torch.from_numpy(z["y"]).to(self.dev)
        images, points = [], []
        for it in r["images"]:
            rgb, valid = read_rgb(it["path"])
            h, w = rgb.shape[:2]
            pts = [(min(h - 1, max(0, int(ny * h))), min(w - 1, max(0, int(nx * w))), c) for nx, ny, c in it["points"]]
            pts = [p for p in pts if valid is None or valid[p[0], p[1]]]
            if pts:
                images.append(rgb)
                points.append(np.array(pts, dtype=int))
        model = net.tune(self.base, images, points, self.replay, self.dev, self.progress(r["id"]),
                         lambda: r["id"] in self.cancelled)
        # 半精度で保存し、以後の推論もその値で行う（保存した重みから同じ結果が出るように）
        state = {k: (v.half() if v.is_floating_point() else v).cpu().numpy() for k, v in model.state_dict().items()}
        save_atomic(r["save"], lambda f: np.savez(f, __meta__=json.dumps(r["meta"], ensure_ascii=False), **state))
        self.model_id = None
        self.use(r["save"], r["meta"]["model_id"])
        return {}

    def predict(self, r):
        self.use(r["weights"], r["model_id"])
        errors = {}
        for i, (src, dst) in enumerate(zip(r["images"], r["out"]), 1):
            if r["id"] in self.cancelled:
                raise net.Cancelled
            try:
                rgb, valid = read_rgb(src)
                m = net.predict_mask(self.model, rgb, self.dev)
                if valid is not None:
                    m &= valid
                save_atomic(dst, lambda f: Image.fromarray(m).save(f, format="PNG"))
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as e:                   # 読めない画像があっても、残りは続ける
                errors[src] = str(e)
            self.send({"id": r["id"], "done": i, "total": len(r["images"])})
        return {"errors": errors}

    def handle(self, r):
        try:
            if r["id"] in self.cancelled:
                raise net.Cancelled
            self.send({"id": r["id"], "ok": True, **{"train": self.train, "predict": self.predict}[r["cmd"]](r)})
        except net.Cancelled:
            self.send({"id": r["id"], "ok": False, "cancelled": True, "error": "取り消しました"})
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            self.send({"id": r["id"], "ok": False, "error": "GPU のメモリが足りません（他の計算が動いていないか確認してください）"})
        except Exception as e:
            traceback.print_exc()
            self.send({"id": r["id"], "ok": False, "error": f"{type(e).__name__}: {e}"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    out = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)                                    # ほかのライブラリの print が通信の行に混ざらないようにする
    lock = threading.Lock()

    def send(d):
        with lock:
            out.write(json.dumps(d, ensure_ascii=False) + "\n")

    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("この Python の PyTorch から GPU が見えません")
    server, jobs = Server(a.assets, a.device, send), queue.Queue()

    def reader():
        for line in sys.stdin.buffer:
            r = json.loads(line.decode("utf-8"))
            if r["cmd"] == "cancel":
                server.cancelled.add(r["target"])
            else:
                jobs.put(r)
        os._exit(0)                                  # アプリが終わった。計算の途中でも終わる

    threading.Thread(target=reader, daemon=True).start()
    while True:
        server.handle(jobs.get())


if __name__ == "__main__":
    main()
