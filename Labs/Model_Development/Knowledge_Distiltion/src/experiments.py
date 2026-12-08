"""Experiment definitions for the extended KD lab.

Every training run is one function call that returns a JSON-able dict and is
cached in reports/runs/<name>.json (see kd.run_cached). The notebook calls the
same functions, so it can either train everything itself or pick up runs that
were trained earlier with this script:

    python src/experiments.py --jobs 3       # trains all runs, 3 processes in parallel
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

TEACHER_WIDTH = 32
TEACHER_EPOCHS = 40
STUDENT_EPOCHS = 30
SEEDS = (0, 1, 2)
SWEEP_T = (1, 2, 4, 8)
SWEEP_ALPHA = (0.1, 0.5)
WIDTHS = (8, 16, 32)
ORIGINAL_LAB = dict(alpha=0.05, temperature=5.0, scale_t2=False)   # the settings in the original notebook
LABEL_SMOOTHING = 0.1
TEACHER_NAME = f"teacher_w{TEACHER_WIDTH}_s0"


def _data():
    import kd
    return kd.load_splits()


def _evaluate(model, splits, teacher_logits=None):
    import kd
    (_, _), (x_va, y_va), (x_te, y_te) = splits
    lv, lt = kd.predict_logits(model, x_va), kd.predict_logits(model, x_te)
    tv, tt = (teacher_logits or (None, None))
    return {"val": kd.metrics_from_logits(lv, y_va, tv), "test": kd.metrics_from_logits(lt, y_te, tt)}


def teacher_path():
    import kd
    return kd.MODELS_DIR / "runs" / f"{TEACHER_NAME}.keras"


def train_teacher():
    import keras
    import kd
    keras.utils.set_random_seed(0)
    splits = _data()
    model = kd.build_teacher(TEACHER_WIDTH)
    t0 = time.perf_counter()
    hist, ep = kd.train(model, splits[0], splits[1], TEACHER_EPOCHS)
    train_s = time.perf_counter() - t0
    teacher_path().parent.mkdir(parents=True, exist_ok=True)
    model.save(teacher_path())
    return {"name": TEACHER_NAME, "kind": "teacher", "width": TEACHER_WIDTH, "seed": 0, "epochs": TEACHER_EPOCHS,
            "params": kd.count_params(model), "macs": kd.conv_macs(model), "history": hist, "epoch_s": ep,
            "train_s": train_s, **_evaluate(model, splits)}


def student_name(kind, width, seed, T=None, alpha=None):
    if kind == "kd":
        return f"kd_w{width}_T{T:g}_a{alpha:g}_s{seed}"
    return f"{kind}_w{width}_s{seed}"


def train_student(kind, width, seed, T=None, alpha=None):
    """kind: scratch | ls (label smoothing) | kd (Hinton loss, T^2) | kdorig (original lab loss)."""
    import keras
    import kd
    name = student_name(kind, width, seed, T, alpha)
    keras.utils.set_random_seed(seed)
    splits = _data()
    teacher = keras.models.load_model(teacher_path())
    t_logits = (kd.predict_logits(teacher, splits[1][0]), kd.predict_logits(teacher, splits[2][0]))
    student = kd.build_student(width)
    cfg = {"name": name, "kind": kind, "width": width, "seed": seed, "epochs": STUDENT_EPOCHS}
    t0 = time.perf_counter()
    if kind in ("kd", "kdorig"):
        if kind == "kdorig":
            T, alpha = ORIGINAL_LAB["temperature"], ORIGINAL_LAB["alpha"]
        model = kd.Distiller(student, teacher, alpha=alpha, temperature=T, scale_t2=(kind == "kd"))
        cfg.update(temperature=T, alpha=alpha, scale_t2=(kind == "kd"))
    else:
        model = student
    hist, ep = kd.train(model, splits[0], splits[1], STUDENT_EPOCHS,
                        label_smoothing=LABEL_SMOOTHING if kind == "ls" else 0.0)
    train_s = time.perf_counter() - t0
    path = kd.MODELS_DIR / "runs" / f"{name}.keras"
    path.parent.mkdir(parents=True, exist_ok=True)
    student.save(path)
    return {**cfg, "params": kd.count_params(student), "macs": kd.conv_macs(student), "history": hist,
            "epoch_s": ep, "train_s": train_s, **_evaluate(student, splits, t_logits)}


def run(spec):
    """spec = (kind, width, seed, T, alpha); trains (or loads) one cached run."""
    import kd
    if spec[0] == "teacher":
        return kd.run_cached(TEACHER_NAME, train_teacher)
    return kd.run_cached(student_name(*spec), lambda: train_student(*spec))


def sweep_specs():
    return [("kd", 16, 0, T, a) for a in SWEEP_ALPHA for T in SWEEP_T]


def best_kd(sweep_results):
    """Pick (T, alpha) on validation accuracy; ties broken by validation NLL."""
    best = max(sweep_results, key=lambda r: (round(r["val"]["accuracy"], 4), -r["val"]["nll"]))
    return best["temperature"], best["alpha"]


def final_specs(T, alpha):
    specs = []
    for s in SEEDS:
        specs += [("scratch", 16, s, None, None), ("ls", 16, s, None, None),
                  ("kdorig", 16, s, None, None), ("kd", 16, s, T, alpha)]
    for w in WIDTHS:
        if w != 16:
            specs += [("scratch", w, 0, None, None), ("kd", w, 0, T, alpha)]
    return specs


def _pool_map(specs, jobs):
    if jobs <= 1:
        return [run(s) for s in specs]
    with ProcessPoolExecutor(jobs) as ex:
        return list(ex.map(run, specs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    t0 = time.perf_counter()
    print("teacher:", json.dumps(run(("teacher",))["test"]), flush=True)
    sweep = _pool_map(sweep_specs(), args.jobs)
    T, alpha = best_kd(sweep)
    print(f"sweep done, best T={T}, alpha={alpha}", flush=True)
    for r in _pool_map(final_specs(T, alpha), args.jobs):
        print(r["name"], json.dumps(r["test"]), flush=True)
    print(f"all runs done in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
