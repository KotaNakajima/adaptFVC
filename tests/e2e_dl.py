# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Kota Nakajima
"""DL 補助の E2E: 実 Tk ウィンドウで、学習 → 推論表示 → プレビュー → 全画像の処理 → 再起動での復元 → CLI → 失敗時の
動きを検証する。dl_assets/ と GPU が要る。元の画像は読むだけで、一時フォルダに写して使う。

使い方: python tests/e2e_dl.py <画像フォルダ> <教師点.json> [結果を残すフォルダ]
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import tkinter as tk
from tkinter import filedialog, messagebox

import numpy as np
from openpyxl import load_workbook

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(errors="replace")

from adaptfvc import dl, suggest                                 # noqa: E402
from adaptfvc.core import calculate_coverage, load_image, predict_mask  # noqa: E402
from adaptfvc.gui import AnnotationApp                           # noqa: E402
from adaptfvc.modelio import annotations_to_portable             # noqa: E402

results, dialogs = [], []


def check(name, ok, info=""):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + (f"  {info}" if info != "" else ""), flush=True)


def wait(root, cond, timeout=300):
    end = time.time() + timeout
    while time.time() < end:
        root.update()
        if cond():
            return True
        time.sleep(0.02)
    return False


def idle(app):
    return app._dl_job is None and app._infer_running is None and app._infer_pending is None


def remove_one_click(app):
    """教師点のある画像を表示して、直前の1クリックを取り消す。学習し直しが必ず起きるようにする"""
    before = dl.fingerprint(annotations_to_portable(app.annotations))
    app.display_image(next(p for p, v in app.annotations.items() if len(v) > 30))
    app.undo_last_annotation()
    assert dl.fingerprint(annotations_to_portable(app.annotations)) != before


def read_run(folder):
    run = sorted(glob.glob(os.path.join(folder, "adaptFVC", "results", "run_*")))[-1]
    ws = load_workbook(glob.glob(os.path.join(run, "*.xlsx"))[0])
    rows = [r for r in ws["結果"].iter_rows(min_row=2, values_only=True) if isinstance(r[0], int)]
    info = {r[0]: r[1] for r in ws["モデル情報"].iter_rows(min_row=2, values_only=True)}
    meta = json.load(open(os.path.join(run, "run_metadata.json"), encoding="utf-8"))
    return run, {r[1]: r[3] for r in rows}, info, meta


def main(src, clicks, keep=None):
    folder = keep or tempfile.mkdtemp(prefix="adaptfvc_dl_")
    os.makedirs(folder, exist_ok=True)
    shutil.rmtree(os.path.join(folder, "adaptFVC"), ignore_errors=True)
    for f in sorted(glob.glob(os.path.join(src, "*.png"))):
        shutil.copyfile(f, os.path.join(folder, os.path.basename(f)))
    filedialog.askdirectory = lambda **k: folder
    for kind in ("showinfo", "showwarning", "showerror"):
        setattr(messagebox, kind, lambda t, m, _k=kind, **k: dialogs.append((_k, t, m)))
    messagebox.askyesno = lambda t, m, **k: dialogs.append(("yesno", t, m)) or True
    errors = lambda: [d for d in dialogs if d[0] == "showerror"]

    root = tk.Tk()
    app = AnnotationApp(root)
    wait(root, lambda: False, .5)
    check("DL の ON/OFF が画面にある", hasattr(app, "dl_status_label") and not app.dl_on.get())
    filedialog.askopenfilename = lambda **k: clicks
    app.load_model_dialog()
    app.display_image(next(iter(app.annotations)))
    wait(root, lambda: idle(app))
    path = app.current_image_path
    rf_cov = app.infer_cache[path][1]
    check("OFF では DL を起動しない", app.dl_helper.proc is None and app.dl_session is None)

    app.dl_on.set(True); app._on_dl_toggle()
    check("学習中は RF だけと表示", "RF" in app.dl_status_label.cget("text"), app.dl_status_label.cget("text"))
    wait(root, lambda: path in app.infer_cache, 60)
    check("学習中も推論表示できる（RF だけ）", abs(app.infer_cache[path][1] - rf_cov) < 1e-9
          and "DL 準備中" in app.infer_status_label.cget("text"), app.infer_status_label.cget("text"))
    t0 = time.time()
    check("DL の学習が終わる", wait(root, lambda: idle(app) and app.dl_session is not None), f"{time.time() - t0:.0f}s")
    cov = app.infer_cache[path][1]
    img, valid = load_image(path)
    both = predict_mask(img, app.model) & dl.read_mask(app.dl_session.mask_dir, path)
    check("推論表示 = RF と DL の共通部分", abs(cov - calculate_coverage(both, valid)) < 1e-9 and cov <= rf_cov,
          f"RF {rf_cov:.1f} → 組み合わせ {cov:.1f}")
    rf, dlm = predict_mask(img, app.model), dl.read_mask(app.dl_session.mask_dir, path)
    ov = np.array(app.infer_cache[path][0])
    check("食い違う画素を削らずに表示する", all(np.array_equal((ov == c).all(-1), m) for c, m in
          ((suggest.COLOR_DL_ONLY, dlm & ~rf), (suggest.COLOR_RF_ONLY, rf & ~dlm))), f"黄 {(dlm & ~rf).sum()} 青 {(rf & ~dlm).sum()} 画素")
    first = app.dl_session

    app.dl_on.set(False); app._on_dl_toggle(); wait(root, lambda: idle(app))
    check("OFF で RF だけに戻る", abs(app.infer_cache[path][1] - rf_cov) < 1e-9)
    app.dl_on.set(True); app._on_dl_toggle(); wait(root, lambda: idle(app))
    check("ON に戻すとすぐ使える（学習し直さない）", app.dl_session is first and abs(app.infer_cache[path][1] - cov) < 1e-9)

    seen = {}
    review = app.review_results
    app.review_results = lambda folder, res, reasons=None: (seen.update(reasons or {}), review(folder, res, reasons))[1]
    app.preview()
    free = [p for p in app.image_paths if p not in set(app.annotation_images)]
    sc = suggest.scores(free, app.model, app.dl_session.mask_dir)
    one = max(free, key=lambda p: sum(sc[p]))                # まとめて計算した値が、1枚ずつの判定と同じか
    img1, dl1 = load_image(one)[0], dl.read_mask(app.dl_session.mask_dir, one)
    alone = tuple(100.0 * suggest.clumps(m).mean() for m in suggest.disagreement(predict_mask(img1, app.model), dl1))
    check("食い違いの計算", np.allclose(sc[one], alone), f"RFだけ {alone[0]:.2f}% DLだけ {alone[1]:.2f}%")
    kinds = [v.split("（")[0] for v in seen.values()]
    best = max(free, key=lambda p: sc[p][1])
    check("プレビューは食い違いの大きい画像を選ぶ", len(seen) == 10 and set(seen) <= set(free) and kinds.count("無作為") >= 3
          and (sc[best][1] < suggest.MIN_PERCENT or next(iter(seen)) == best), list(seen.values()))
    check("プレビュー", len(glob.glob(os.path.join(folder, "adaptFVC", "previews", "preview_1", "*"))) == 10 and not errors())
    for w in [w for w in root.winfo_children() if isinstance(w, tk.Toplevel)]:
        w.destroy()
    t0 = time.time()
    app.process_all()
    run, fvc, info, meta = read_run(folder)
    check("全画像の処理", len(fvc) == len(app.image_paths) and None not in fvc.values() and not errors(), f"{time.time() - t0:.0f}s")
    check("Excel の値 = 推論表示の値", abs(fvc[os.path.basename(path)] - round(cov, 2)) < 1e-6)
    check("DL の使用が記録される", "DL 補助" in info and meta["dl"]["model_id"] == first.model.id
          and os.path.exists(meta["dl"]["weights_path"]))

    # 教師点を1つ消して学習(T) → 終わる前にもう1点消して学習(T) → 最後の教師点の DL だけが残る
    remove_one_click(app); app.train_model_ui()
    started = wait(root, lambda: app._dl_job is not None and app._dl_job.progress[0] > 20, 60)
    remove_one_click(app); app.train_model_ui()
    app.process_all()                                        # 学習の終わりを待ってから処理する
    _, _, _, meta2 = read_run(folder)
    check("学習の途中でやり直しても、全画像の処理は最後の教師点の DL を使う",
          started and meta2["dl"]["model_id"] != first.model.id and meta2["dl"]["fingerprint"] == dl.fingerprint(app.model_annotations) and not errors())
    second = app.dl_session
    _, fvc2, _, _ = read_run(folder)

    child = app.dl_helper.proc
    app._on_close()
    check("アプリを閉じると DL のプロセスも終わる", child.poll() is not None)

    root = tk.Tk()
    app = AnnotationApp(root)
    wait(root, lambda: app.model is not None, 30)
    check("再起動で DL も ON のまま復元（学習し直さない）", app.dl_on.get() and app.dl_session is not None
          and app.dl_session.model.id == second.model.id)
    wait(root, lambda: idle(app))

    # DL のプロセスが落ちたら、RF だけで続けずに知らせる。次の依頼では起動し直す
    shutil.rmtree(app.dl_session.mask_dir)
    app.dl_session.ensure_masks([path])
    app.dl_helper.proc.kill(); app.dl_helper.proc.wait()
    shutil.rmtree(app.dl_session.mask_dir)
    app.process_all()
    check("DL のプロセスが落ちても起動し直して処理できる", not errors() and read_run(folder)[1] == fvc2, errors())
    app._cancel_dl_job()
    app.dl_helper.config = {**app.dl_helper.config, "device": "cuda:99"}
    app.dl_helper.close()
    remove_one_click(app); app.train_model_ui()
    wait(root, lambda: idle(app))
    check("学習に失敗したら知らせて OFF にする", len(errors()) == 1 and not app.dl_on.get(), errors()[-1][2][-120:] if errors() else "")
    app._on_close()

    out = subprocess.run([sys.executable, "-m", "adaptfvc", "--batch", folder, "--model",
                          glob.glob(os.path.join(run, "model_*.pkl"))[0], "--dl"], cwd=ROOT, capture_output=True,
                         text=True, encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    _, fvc3, _, _ = read_run(folder)
    check("CLI --dl: 保存した重みから同じ結果が出る", out.returncode == 0 and fvc3 == fvc, (out.stdout + out.stderr)[-200:])
    out = subprocess.run([sys.executable, "-m", "adaptfvc", "--batch", folder, "--model",
                          glob.glob(os.path.join(run, "model_*.pkl"))[0]], cwd=ROOT, capture_output=True,
                         text=True, encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    _, fvc4, info4, meta4 = read_run(folder)
    check("--dl なしでは RF だけで、記録も従来どおり", out.returncode == 0 and "DL 補助" not in info4 and "dl" not in meta4
          and all(fvc[k] <= fvc4[k] for k in fvc) and "--dl" in out.stdout)

    os.environ["ADAPTFVC_DL_ASSETS"] = os.path.join(folder, "none")
    root = tk.Tk()
    app = AnnotationApp(root)
    wait(root, lambda: app.model is not None, 30)
    check("dl_assets が無い PC では画面に出ない", app.dl_helper is None and not hasattr(app, "dl_status_label"))
    app._on_close()
    if keep is None:
        shutil.rmtree(folder, ignore_errors=True)
    print(f"\n{sum(results)}/{len(results)} passed")
    return len(results) - sum(results)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
