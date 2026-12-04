import argparse
import json
import os

os.environ["KERAS_BACKEND"] = "jax"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import jax
import keras
import numpy as np

jax.config.update("jax_default_matmul_precision", "highest")

from baselines import fit_npv_lut, oracle_pred, rmse
from data import load_memmap, split_runs
from train import SCALE, predict


def bin_stats(pred, mu, edges=np.arange(10, 50, 2)):
    lo, n_list, r_list, b_list = [], [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (mu >= a) & (mu < b)
        cnt = int(m.sum())
        lo.append(float(a))
        n_list.append(cnt)
        if cnt >= 500:
            diff = pred[m] - mu[m]
            r_list.append(float(np.sqrt(np.mean(diff ** 2))))
            b_list.append(float(np.mean(diff)))
        else:
            r_list.append(None)
            b_list.append(None)
    return {"lo": lo, "n": n_list, "rmse": r_list, "bias": b_list}


def pred_cal_stats(pred, mu, edges=np.arange(12, 46, 2)):
    lo, n_list, diff_list = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (pred >= a) & (pred < b)
        cnt = int(m.sum())
        if cnt >= 1000:
            lo.append(float(a))
            n_list.append(cnt)
            diff_list.append(float(np.mean(mu[m] - pred[m])))
    return {"lo": lo, "n": n_list, "true_minus_pred": diff_list}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="main")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", default="results/eval_bins.json")
    args = ap.parse_args()

    x_mm, mu_mm, run_mm = load_memmap()
    tr_r, _, te_r = split_runs(args.split)
    run_arr, mu_arr = np.asarray(run_mm), np.asarray(mu_mm)

    tr_idx = np.flatnonzero(np.isin(run_arr, tr_r))
    te_idx = np.flatnonzero(np.isin(run_arr, te_r))
    mu_tr, mu_te = mu_arr[tr_idx], mu_arr[te_idx]

    def get_npv(idx):
        out = np.empty(len(idx), dtype=np.int16)
        for i in range(0, len(idx), 500_000):
            sl = idx[i:i + 500_000]
            out[i:i + len(sl)] = (x_mm[sl, :, 3] > 0).sum(1)
        return out

    npv_tr, npv_te = get_npv(tr_idx), get_npv(te_idx)
    p_lin = np.polynomial.Polynomial.fit(npv_tr, mu_tr, 1)(npv_te)
    _, tbl = fit_npv_lut(npv_tr, mu_tr)
    p_lut = tbl[np.clip(npv_te, 0, 63)]
    p_orc = oracle_pred(mu_te, mu_tr)

    out = {}
    for label, pred in [("npv_linear", p_lin), ("npv_lut", p_lut), ("oracle_train_prior", p_orc)]:
        out[label] = {"rmse": rmse(pred, mu_te), "bins": bin_stats(pred, mu_te), "cal": pred_cal_stats(pred, mu_te)}

    x_te = np.empty((len(te_idx), 48, 4), dtype=np.float16)
    for i in range(0, len(te_idx), 500_000):
        sl = te_idx[i:i + 500_000]
        c = np.asarray(x_mm[sl, :, :], dtype=np.float16)
        c *= SCALE
        c[:, :, 1:3] = np.clip(c[:, :, 1:3], -16.0, 16.0)
        x_te[i:i + len(sl)] = c

    for spec in args.models:
        label, rest = spec.split("=", 1)
        path, k_str = rest.rsplit(":", 1)
        k = int(k_str)
        m = keras.models.load_model(path)
        pred = predict(m, x_te[:, :k, :])
        out[label] = {"rmse": rmse(pred, mu_te), "bins": bin_stats(pred, mu_te), "cal": pred_cal_stats(pred, mu_te)}
        print(f"  {label}: rmse={out[label]['rmse']:.4f}", flush=True)

    json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
