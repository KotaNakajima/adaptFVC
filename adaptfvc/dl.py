# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Kota Nakajima
"""DL 補助（U-Net）。RF と U-Net の両方が植物と判定した画素だけを植物にする。

U-Net は PyTorch のある別の Python で動かす（adaptfvc_dl/server.py）。アプリ本体には PyTorch を入れない。
子プロセスとのやり取りは標準入出力とファイルだけで、ネットワークは使わない。

使うには dl_assets/ が要る（無い PC では画面に何も出ず、従来と同じに動く）:
    config.json          {"python": PyTorch のある python.exe, "device": "cuda"}
    unet_vegann.pth      事前学習の重み        ┐ adaptfvc_dl/prepare_assets.py で作る
    vegann_replay.npz    追加学習に混ぜる画像  ┘
場所はリポジトリの直下（exe では exe の隣）。環境変数 ADAPTFVC_DL_ASSETS で変えられる。

教師点と同じく、重みは RF のモデルの隣に <モデル名>_dl.npz で置く。GPU の計算は完全には再現しないので、
教師点から作り直すのではなく、重みそのものを残す。
"""

import collections
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime

import numpy as np
from PIL import Image

DL_VERSION = 1
RULE = "RF と U-Net の両方が植物とした画素だけを植物とする"
ASSET_FILES = ("config.json", "unet_vegann.pth", "vegann_replay.npz")


def _root():
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def assets_dir():
    return os.environ.get("ADAPTFVC_DL_ASSETS") or os.path.join(_root(), "dl_assets")


def load_config():
    """DL 補助が使えるなら設定を、使えないなら None を返す"""
    d = assets_dir()
    if not all(os.path.isfile(os.path.join(d, f)) for f in ASSET_FILES):
        return None
    try:
        with open(os.path.join(d, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        server = cfg.get("server") or os.path.join(_root(), "adaptfvc_dl", "server.py")
        if os.path.isfile(cfg["python"]) and os.path.isfile(server):
            return {"python": cfg["python"], "device": cfg.get("device", "cuda"), "server": server, "assets": d}
    except Exception as e:
        print(f"DL 補助の設定を読めません: {e}")
    return None


def fingerprint(portable, long_side=None):
    """教師点（画像名・座標・クラス）と縮小サイズのハッシュ。RF と同じ教師点・同じ大きさの画像で学習したかの照合に使う"""
    rows = sorted((name, a["ny"], a["nx"], a["class"] == "plant") for name, pts in portable.items() for a in pts)
    return hashlib.sha256(json.dumps([DL_VERSION, long_side, rows], ensure_ascii=False).encode("utf-8")).hexdigest()


def weights_beside(model_path):
    """RF のモデル (.pkl) の隣に置く DL の重みのパス"""
    return os.path.splitext(model_path)[0] + "_dl.npz"


def copy_weights(src, dst):
    if os.path.abspath(src) != os.path.abspath(dst):
        shutil.copyfile(src, dst + ".tmp")
        os.replace(dst + ".tmp", dst)


class DLModel:
    """追加学習した U-Net（重みファイルへの参照）"""

    def __init__(self, path, meta):
        self.path, self.meta, self.id = path, meta, meta["model_id"]

    @classmethod
    def open(cls, path, portable, long_side=None):
        """重みが、この教師点と縮小サイズで学習したものなら開く。違う・無い・壊れているときは None"""
        if not path or not os.path.isfile(path):
            return None
        try:
            with np.load(path, allow_pickle=False) as z:
                meta = json.loads(str(z["__meta__"]))
            return cls(path, meta) if meta["fingerprint"] == fingerprint(portable, long_side) else None
        except Exception as e:
            print(f"DL の重みを読めません（{os.path.basename(path)}）: {e}")
            return None


class Job:
    """子プロセスへの依頼1件。done が立つまで progress を見て待つ"""

    def __init__(self, rid):
        self.id, self.done, self.result, self.progress = rid, threading.Event(), None, (0, 0)
        self.t0 = time.time()

    def finish(self, result):
        self.result = result
        self.done.set()

    @property
    def ok(self):
        return bool(self.result and self.result.get("ok"))

    @property
    def cancelled(self):
        return bool(self.result and self.result.get("cancelled"))

    @property
    def error(self):
        return (self.result or {}).get("error", "")

    def wait(self, tick=None):
        """終わるまで待つ。tick(done, total) を約 0.1 秒ごとに呼ぶ（画面を止めないため）"""
        while not self.done.wait(0.1):
            if tick:
                tick(*self.progress)
        return self


class DLHelper:
    """子プロセスの起動と送受信。最初の依頼のときに起動し、落ちていたら次の依頼で起動し直す"""

    def __init__(self, config):
        self.config, self.proc, self.jobs = config, None, {}
        self.next_id, self.lock = 0, threading.Lock()

    def _start(self):
        c = self.config
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "_PYI", "TCL_", "TK_"))}
        env["PYTHONIOENCODING"] = "utf-8"
        proc = subprocess.Popen(
            [c["python"], "-u", c["server"], "--assets", c["assets"], "--device", c["device"]],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=flags, env=env)
        log = collections.deque(maxlen=30)
        err = threading.Thread(target=self._drain, args=(proc, log), daemon=True)
        err.start()
        threading.Thread(target=self._read, args=(proc, log, err), daemon=True).start()
        self.proc = proc

    @staticmethod
    def _drain(proc, log):
        for line in proc.stderr:
            log.append(line.decode("utf-8", "replace").rstrip())

    def _read(self, proc, log, err):
        for line in proc.stdout:
            try:
                d = json.loads(line.decode("utf-8"))
            except ValueError:
                continue
            with self.lock:
                job = self.jobs.pop(d["id"], None) if "ok" in d else self.jobs.get(d["id"])
            if job is None:
                continue
            if "ok" in d:
                job.finish(d)
            else:
                job.progress = (d["done"], d["total"])
        # 子プロセスが終わった。待っている依頼があれば失敗にする
        err.join(2)
        with self.lock:
            dead = [j for j in self.jobs.values() if j.proc is proc]
            for j in dead:
                del self.jobs[j.id]
        last = next((s for s in reversed(log) if s.strip()), "")
        for j in dead:
            j.finish({"ok": False, "error": f"DL のプロセスが止まりました。{last}"})

    def request(self, **msg):
        with self.lock:
            self.next_id += 1
            job = Job(self.next_id)
            try:
                if self.proc is None or self.proc.poll() is not None:
                    self._start()
                job.proc = self.proc
                self.jobs[job.id] = job
                self._write({"id": job.id, **msg})
            except OSError as e:
                self.jobs.pop(job.id, None)
                job.finish({"ok": False, "error": f"DL のプロセスを起動できません: {e}"})
        return job

    def _write(self, msg):
        self.proc.stdin.write((json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def cancel(self, job):
        with self.lock:
            if job.id in self.jobs:
                try:
                    self._write({"id": 0, "cmd": "cancel", "target": job.id})
                except OSError:
                    pass

    def close(self):
        proc, self.proc = self.proc, None
        if proc is None:
            return
        try:
            proc.stdin.close()                       # 子プロセスはこれを見て自分で終わる
            proc.wait(5)
        except Exception:
            proc.kill()

    # ---- 依頼 ----
    def train(self, annotations, portable, save_path, long_side=None):
        """教師点 {画像のパス: 点列} で追加学習する。終わったら DLModel.open で開ける"""
        images = [{"path": p, "points": [[float(a["nx"]), float(a["ny"]), int(a["class"] == "plant")] for a in pts]}
                  for p, pts in sorted(annotations.items()) if pts]
        meta = {"model_id": f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}", "dl_version": DL_VERSION,
                "fingerprint": fingerprint(portable, long_side), "resize_long_side": long_side, "rule": RULE, "n_images": len(images)}
        return self.request(cmd="train", images=images, save=save_path, meta=meta)

    def predict(self, model, image_paths, mask_dir):
        """まだマスクの無い画像を判定し、mask_dir に書く"""
        todo = [p for p in image_paths if not _has_mask(mask_dir, p)]
        return self.request(cmd="predict", weights=model.path, model_id=model.id, images=todo,
                            out=[mask_path(mask_dir, p) for p in todo])


def mask_path(mask_dir, image_path):
    return os.path.join(mask_dir, os.path.basename(image_path) + ".png")


def _has_mask(mask_dir, image_path):
    """判定済みで、そのあと画像が差し替わっていないか"""
    try:
        return os.path.getmtime(mask_path(mask_dir, image_path)) >= os.path.getmtime(image_path)
    except OSError:
        return False


def read_mask(mask_dir, image_path):
    """DL のマスク (bool)。無いときは RF だけの結果で済ませず、エラーにする"""
    p = mask_path(mask_dir, image_path)
    if not _has_mask(mask_dir, image_path):
        raise FileNotFoundError("DL の判定がありません")
    with Image.open(p) as im:
        return np.asarray(im.convert("1"))


class Session:
    """推論に渡す一式（モデル・子プロセス・マスクの置き場所）。学習し直すと別の Session になる"""

    def __init__(self, helper, model, cache_dir):
        self.helper, self.model = helper, model
        self.mask_dir = os.path.join(cache_dir, model.id)

    def ensure_masks(self, image_paths, tick=None):
        os.makedirs(self.mask_dir, exist_ok=True)
        if all(_has_mask(self.mask_dir, p) for p in image_paths):
            return
        job = self.helper.predict(self.model, image_paths, self.mask_dir).wait(tick)
        if not job.ok:
            raise RuntimeError(f"DL の判定に失敗しました: {job.error}")

    def mask(self, image_path):
        self.ensure_masks([image_path])
        return read_mask(self.mask_dir, image_path)


def clean_masks(cache_dir, keep=None):
    """前の学習で作ったマスクを消す（残すのは keep の分だけ）"""
    if os.path.isdir(cache_dir):
        for d in os.listdir(cache_dir):
            if d != keep:
                shutil.rmtree(os.path.join(cache_dir, d), ignore_errors=True)
