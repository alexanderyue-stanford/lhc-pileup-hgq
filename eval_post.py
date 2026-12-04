import json
import os
import subprocess

os.environ["KERAS_BACKEND"] = "jax"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import jax
import keras
import numpy as np

jax.config.update("jax_default_matmul_precision", "highest")
from baselines import run_bootstrap_ci
from data import load_memmap, split_runs
from train import SCALE, predict

x_mm, mu_mm, run_mm = load_memmap()
run_arr, mu_arr = np.asarray(run_mm), np.asarray(mu_mm)


def load_test_only(split, fold=0, k=48):
    _, _, te_r = split_runs(split, fold)
    idx = np.flatnonzero(np.isin(run_arr, te_r))
    x = np.empty((len(idx), k, 4), dtype=np.float16)
    for i in range(0, len(idx), 500_000):
        sl = idx[i:i + 500_000]
        c = np.asarray(x_mm[sl, :k, :], dtype=np.float16)
        c *= SCALE
        c[:, :, 1:3] = np.clip(c[:, :, 1:3], -16.0, 16.0)
        x[i:i + len(sl)] = c
    return x, mu_arr[idx].copy(), run_arr[idx].copy()


base = json.load(open("results/baselines.json"))
out = {"cv": [], "time": {}, "time_rev": {}}
for f in range(5):
    xte, yte, rte = load_test_only("cv", f)
    m = keras.models.load_model(f"results/float_cv{f}/best.keras")
    p = predict(m, xte, bs=16384)
    r, ci = run_bootstrap_ci(p, yte, rte)
    raw = json.load(open(f"results/float_cv{f}/result.json"))["best"]["test_rmse"]
    out["cv"].append({
        "fold": f, "rmse": r, "ci": ci, "raw_rmse": raw,
        "npv_linear": base["cv"][f]["npv_linear"]["rmse"],
        "oracle": base["cv"][f]["oracle_train_prior"]["rmse"],
    })
    print(f"cv{f}: {r:.4f} (raw {raw:.4f})", flush=True)
for name, sp in [("float_time", "time"), ("float_time_rev", "time_rev")]:
    xte, yte, rte = load_test_only(sp, 0)
    m = keras.models.load_model(f"results/{name}/best.keras")
    p = predict(m, xte, bs=16384)
    r, ci = run_bootstrap_ci(p, yte, rte)
    raw = json.load(open(f"results/{name}/result.json"))["best"]["test_rmse"]
    out[sp] = {
        "rmse": r, "ci": ci, "raw_rmse": raw,
        "npv_linear": base[sp]["npv_linear"]["rmse"],
        "oracle": base[sp]["oracle_train_prior"]["rmse"],
    }
    print(f"{name}: {r:.4f} (raw {raw:.4f})", flush=True)
json.dump(out, open("results/cv_time_clamped.json", "w"), indent=1)
print("Saved results/cv_time_clamped.json", flush=True)


def ckpt(sweep, lut):
    r = next(x for x in map(json.loads, open(f"results/{sweep}/synth.jsonl")) if x["lut"] == lut)
    return f"results/{sweep}/pareto/" + r["model"]


cmd = [
    "python", "eval_bins.py", "--split", "main", "--out", "results/eval_bins.json", "--models",
    "float_main=results/float_main/best.keras:48",
    "hgqlut_2567=" + ckpt("hgqlut_main_w8_k32_s1", 2567) + ":32",
    "hgqlut_8145=" + ckpt("hgqlut_main_w8_k32_distill", 8145) + ":32",
    "hgq_6771=" + ckpt("hgq_main_k48_s1", 6771) + ":48",
]
subprocess.run(cmd, check=True)
