import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from data import load_memmap, split_runs

OUT_DIR = Path("results")


def rmse(pred, mu):
    return float(np.sqrt(np.mean((pred - mu) ** 2)))


def run_bootstrap_ci(pred, mu, run, n_boot=10000, seed=0):
    uniq = np.unique(run)
    ss = np.array([float(((pred[run == r] - mu[run == r]) ** 2).sum()) for r in uniq])
    cnt = np.array([int((run == r).sum()) for r in uniq])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot = np.sqrt(ss[idx].sum(1) / cnt[idx].sum(1))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(np.sqrt(ss.sum() / cnt.sum())), [float(lo), float(hi)]


def oracle_pred(mu, prior_mu, seed=0):
    n = np.random.default_rng(seed).poisson(mu)
    grid, w = np.unique(np.round(prior_mu, 1), return_counts=True)
    pos = grid > 0
    grid, w = grid[pos], w[pos]
    k = np.arange(n.max() + 1)[:, None]
    logp = k * np.log(grid) - grid + np.log(w)
    p = np.exp(logp - logp.max(1, keepdims=True))
    return ((p * grid).sum(1) / p.sum(1))[n]


def fit_npv_lut(npv_tr, mu_tr):
    mean_mu = float(mu_tr.mean())
    tbl = np.full(64, mean_mu, dtype=np.float64)
    for k in range(64):
        m = npv_tr == k
        if m.sum() >= 20:
            tbl[k] = float(mu_tr[m].mean())
        elif k > 0:
            tbl[k] = tbl[k - 1]
    q = np.clip(np.round(tbl * 4), 0, 255).astype(int)
    return q, q / 4.0


def write_and_synth_npvlut(q_vals, verilog_path=Path("hw/npvlut.v")):
    cases = "\n".join(f"      6'd{k}: mu = 8'd{v};" for k, v in enumerate(q_vals))
    src = f"""module npvlut(input clk, input [47:0] valid, output reg [7:0] mu_q);
  integer i; reg [5:0] npv; reg [7:0] mu;
  always @* begin npv = 0; for (i = 0; i < 48; i = i + 1) npv = npv + valid[i]; end
  always @* begin
    case (npv)
{cases}
      default: mu = 8'd0;
    endcase
  end
  always @(posedge clk) mu_q <= mu;
endmodule
"""
    verilog_path.parent.mkdir(parents=True, exist_ok=True)
    verilog_path.write_text(src)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "npvlut.v"
        p.write_text(src)
        subprocess.run(
            ["yowasp-yosys", "-q", "-p", "read_verilog npvlut.v; synth_xilinx -family xcup -flatten -top npvlut; tee -q -o stat.txt stat"],
            cwd=td, check=True,
        )
        stat = (Path(td) / "stat.txt").read_text()
    count = lambda pat: sum(int(n) for n in re.findall(rf"(\d+)\s+{pat}", stat))
    return {"lut": count(r"LUT\d"), "ff": count(r"FD\w*"), "dsp": count(r"DSP\w*"), "latency_ns": 5.0}


def eval_split(x, mu, run, tr_runs, va_runs, te_runs, synth_lut=False):
    m_tr = np.isin(run, tr_runs)
    m_va = np.isin(run, va_runs)
    m_te = np.isin(run, te_runs)

    def get_npv(mask):
        idx = np.flatnonzero(mask)
        out = np.empty(len(idx), dtype=np.int16)
        for i in range(0, len(idx), 500_000):
            sl = idx[i:i + 500_000]
            out[i:i + len(sl)] = (x[sl, :, 3] > 0).sum(1)
        return out

    npv_tr, mu_tr = get_npv(m_tr), mu[m_tr]
    npv_te, mu_te, run_te = get_npv(m_te), mu[m_te], run[m_te]
    mu_va = mu[m_va]

    p_mean = np.full_like(mu_te, mu_tr.mean())
    poly1 = np.polynomial.Polynomial.fit(npv_tr, mu_tr, 1)
    p_lin = poly1(npv_te)
    q_vals, tbl = fit_npv_lut(npv_tr, mu_tr)
    p_lut = tbl[np.clip(npv_te, 0, 63)]
    p_orc = oracle_pred(mu_te, mu_tr)

    res = {
        "counts": {
            "train_runs": int(len(tr_runs)), "val_runs": int(len(va_runs)), "test_runs": int(len(te_runs)),
            "train_events": int(m_tr.sum()), "val_events": int(m_va.sum()), "test_events": int(m_te.sum()),
            "train_mu_mean": float(mu_tr.mean()), "val_mu_mean": float(mu_va.mean()), "test_mu_mean": float(mu_te.mean()),
            "train_mu_std": float(mu_tr.std()), "test_mu_std": float(mu_te.std()),
        }
    }
    for name, pred in [("mean", p_mean), ("npv_linear", p_lin), ("npv_lut", p_lut), ("oracle_train_prior", p_orc)]:
        r, ci = run_bootstrap_ci(pred, mu_te, run_te)
        res[name] = {"rmse": r, "ci": ci}
    if synth_lut:
        res["npv_lut_hw"] = write_and_synth_npvlut(q_vals)
    return res


def main():
    OUT_DIR.mkdir(exist_ok=True)
    x, mu, run = load_memmap()
    out = {}
    for mode in ["main", "time", "time_rev"]:
        tr, va, te = split_runs(mode)
        out[mode] = eval_split(x, mu, run, tr, va, te, synth_lut=(mode == "main"))
        print(f"=== {mode} ===", json.dumps(out[mode], indent=1), flush=True)
    cv = []
    for fold in range(5):
        tr, va, te = split_runs("cv", fold)
        cv.append(eval_split(x, mu, run, tr, va, te))
    out["cv"] = cv
    print("=== cv means ===")
    for k in ["mean", "npv_linear", "npv_lut", "oracle_train_prior"]:
        vals = [f[k]["rmse"] for f in cv]
        print(f"  {k}: {np.mean(vals):.3f} +- {np.std(vals, ddof=1):.3f}")
    json.dump(out, open(OUT_DIR / "baselines.json", "w"), indent=1)


if __name__ == "__main__":
    main()
