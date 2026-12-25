# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Kota Nakajima
"""教師点の目安（開始と完了の基準）の E2E: 実 Tk ウィンドウで、不足の表示 → 学習 → 画像を足して学習し直す →
完了の表示 → 再起動しても続きから、を合成画像で検証する。GPU は要らない。

使い方: python tests/e2e_goal.py
"""
import os
import shutil
import sys
import tempfile
import time
import tkinter as tk
from tkinter import filedialog, messagebox

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(errors="replace")
os.environ["ADAPTFVC_DL_ASSETS"] = os.path.join(ROOT, "none")

from adaptfvc import goal                                        # noqa: E402
from adaptfvc.core import load_image, predict_mask               # noqa: E402
from adaptfvc.gui import AnnotationApp                           # noqa: E402

results = []


def check(name, ok, info=""):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + (f"  {info}" if info != "" else ""), flush=True)


def make_images(d, n=20, size=96):
    """左が緑、右が茶。境目の位置を変える。画像の後半は色を少しずらす"""
    rng = np.random.default_rng(0)
    for i in range(n):
        a = np.empty((size, size, 3)); a[:] = (125, 95, 65)
        a[:, :20 + 3 * i] = (60, 150, 50)
        a = a + rng.normal(0, 6, a.shape)
        Image.fromarray(a.clip(0, 255).astype(np.uint8)).save(os.path.join(d, f"plot{i:02d}.png"))


def click(app, i, n=5, wrong=False):
    """i 枚目に植物 n・土壌 n クリック（補間なし）。wrong: クラスを逆に打つ"""
    path = app.image_paths[i]
    ys = np.linspace(.1, .9, n)
    for cls, x in (("plant", .08), ("soil", .95)):
        for y in ys:
            app._append_annotation_points(path, ("soil" if cls == "plant" else "plant") if wrong else cls, [(x, y)])


def main():
    folder = tempfile.mkdtemp(prefix="adaptfvc_goal_")
    make_images(folder)
    filedialog.askdirectory = lambda **k: folder
    for kind in ("showinfo", "showwarning", "showerror"):
        setattr(messagebox, kind, lambda t, m, _k=kind, **k: print(_k, t, m))
    messagebox.askyesno = lambda *a, **k: True

    def start():
        root = tk.Tk()
        app = AnnotationApp(root)
        end = time.time() + .6
        while time.time() < end:
            root.update(); time.sleep(.02)
        return root, app

    def settle():
        end = time.time() + 60
        while time.time() < end and (app._goal_job or app._infer_running or app._infer_pending):
            root.update(); time.sleep(.02)

    root, app = start()
    text = lambda: app.goal_label.cget("text")
    train = lambda: (app.train_model_ui(), settle())
    check("何も打っていないとき", "画像5枚・植物25クリック・土壌25クリック" in text(), text())

    sizes, shown = set(), text()                 # 文の数字が変わっても画像の欄が動かない（動くと画像が揺れる）
    for p in range(1, 26):
        for i in range(1, 6):
            app.goal_label.config(text=f"👉学習の目安まで、あと画像{i}枚・植物{p}クリック・土壌25クリック")
            root.update_idletasks()
            sizes.add((app.image_canvas.winfo_width(), app.image_canvas.winfo_height()))
    app.goal_label.config(text=shown)
    check("目安の文が変わっても画像の欄の大きさは同じ", len(sizes) == 1, sizes)

    def tap(x, y):
        e = tk.Event(); e.x, e.y = x, y
        app.on_image_click(e)
    here = app.current_image_path
    tap(100, 100); tap(130, 100)
    app.display_image(here); app.on_mousewheel_zoom(app._fake_wheel_event(120)); app.on_zoom_reset()
    check("同じ画像を描き直しても連続注釈は続く", app.seq_count == 2, app.seq_count)
    app.undo_last_annotation()
    check("取り消すと連続注釈は最初から", app.seq_count == 0, app.seq_count)
    tap(100, 130); app.navigate_next()
    check("画像を移ると連続注釈は最初から", app.seq_count == 0, app.seq_count)
    app.annotations, app.annotation_groups = {}, {}
    for i in range(4):
        click(app, i)
    check("途中", "画像1枚・植物5クリック・土壌5クリック" in text(), text())
    app.display_image(app.image_paths[3]); app.undo_last_annotation()
    check("取り消すと戻る", "土壌6クリック" in text(), text())
    app._append_annotation_points(app.image_paths[3], "soil", [(.95, .9)])
    train()
    check("目安に届かなくても学習できる", app.model is not None and "あと画像1枚" in text(), text())
    click(app, 4)
    check("開始の目安に届く", text().startswith("👉学習(T)できます") and "あと画像5枚" in text(), text())
    train()
    check("学習後は次の枚数を示す", "あと画像5枚" in text() and "プレビュー" in text(), text())
    first = app.goal_history.entries[-1]
    img = load_image(app.image_paths[7])[0]
    check("測った植被率 = 判定の植被率", abs(first["fvc"]["plot07.png"] - 100 * predict_mask(img, app.model).mean()) < 1e-9)

    for i in range(5, 9):
        click(app, i)
    train()
    click(app, 9)
    train()
    last = app.goal_history.entries[-1]
    n, moved = app.goal_history.change(last)
    check("比べる相手は5枚少ない学習（直前の9枚ではない）", n == 5 and abs(moved - np.mean(
        [abs(last["fvc"][k] - first["fvc"][k]) for k in first["fvc"]])) < 1e-9, f"{moved:.2f}pt")
    check("動きが小さければ完了", moved < 1 and text().startswith("✅") and "十分です" in text(), text())

    app._on_close()
    root, app = start()
    settle()
    check("再起動しても表示が続く", app.model is not None and text().startswith("✅"), text())
    click(app, 10)
    check("教師点を足すと完了を取り下げる", "学習(T)できます" in text() and "✅" not in text(), text())
    for i in range(11, 15):
        click(app, i, n=30, wrong=True)
    train()
    n, moved = app.goal_history.change(app.goal_history.entries[-1])
    check("動きが大きければ完了にしない", n == 5 and moved >= 1 and "✅" not in text() and "目安1pt未満" in text(), text())
    root.update()
    app._on_close()

    h = goal.History(os.path.join(folder, "none.json"))
    h.add("a", False, ["1", "2"], {"p": 10.0}); h.add("b", False, list("345678"), {"p": 10.0})
    check("別の教師点とは比べない", h.change(h.entries[-1]) is None)
    h.add("c", True, list("12345678"), {"p": 10.0})
    check("DL 補助の有無が違う学習とは比べない", h.change(h.entries[-1]) is None)
    check("壊れた記録は無視する", goal.History(__file__).entries == [])
    check("枚数の少ないフォルダ", goal.start_shortage(3, 25, 25, 3) == (0, 0, 0))
    shutil.rmtree(folder, ignore_errors=True)
    print(f"\n{sum(results)}/{len(results)} passed")
    return len(results) - sum(results)


if __name__ == "__main__":
    sys.exit(main())
