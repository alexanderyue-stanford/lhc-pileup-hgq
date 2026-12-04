import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import jax
import keras
import numpy as np

jax.config.update("jax_default_matmul_precision", "highest")
from da4ml.codegen import RTLModel
from da4ml.converter import trace_model
from da4ml.trace import comb_trace

from train import load_split_arrays, predict

CLOCK_NS = 5.0


def yosys_synth(src: Path, top: str, has_mem: bool):
    files = " ".join(str(p.relative_to(src)) for p in sorted(src.glob("**/*.v")) if "wrapper" not in p.name)
    memdir = src / "memfiles"
    if memdir.exists():
        for mf in memdir.glob("*.mem"):
            shutil.copy2(mf, src / mf.name)
    if has_mem:
        cmd = (
            f"read_verilog -defer {files}; hierarchy -check -top {top}; proc; opt; memory_map; "
            f"synth_xilinx -family xcup -flatten -top {top}; tee -q -o stat.txt stat"
        )
    else:
        cmd = f"read_verilog -defer {files}; synth_xilinx -family xcup -flatten -top {top}; tee -q -o stat.txt stat"
    subprocess.run(["yowasp-yosys", "-q", "-p", cmd], cwd=src, check=True)
    stat = (src / "stat.txt").read_text()
    count = lambda pat: sum(int(n) for n in re.findall(rf"(\d+)\s+{pat}", stat))
    return {"lut": count(r"LUT\d"), "ff": count(r"FD\w*"), "dsp": count(r"DSP\w*")}


def select_val_front(pareto_dict, min_ebops=30, max_ebops=100_000):
    items = [(name, v) for name, v in pareto_dict.items() if min_ebops <= v["ebops"] <= max_ebops]
    items.sort(key=lambda kv: kv[1]["ebops"])
    front = []
    best_val = float("inf")
    for name, v in items:
        if v["val"] < best_val:
            best_val = v["val"]
            front.append((name, v))
    return front


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep_dir", type=Path)
    ap.add_argument("--min-ebops", type=int, default=30)
    ap.add_argument("--max-ebops", type=int, default=100_000)
    ap.add_argument("--n-exact", type=int, default=100_000)
    args = ap.parse_args()

    res = json.load(open(args.sweep_dir / "result.json"))
    targs = res["args"]
    _, _, (xte, yte, rte) = load_split_arrays(targs["split"], targs["fold"], targs["k"], targs["mask"])
    front = select_val_front(res["pareto"], args.min_ebops, args.max_ebops)
    print(f"[{args.sweep_dir.name}] {len(front)} checkpoints on val Pareto front (of {len(res['pareto'])})", flush=True)

    synth_path = args.sweep_dir / "synth.jsonl"
    done = {}
    if synth_path.exists():
        for line in open(synth_path):
            r = json.loads(line)
            done[r["model"]] = r

    has_mem = targs["mode"] == "hgqlut"
    rtl_base = args.sweep_dir / "rtl"
    for name, info in front:
        if name in done:
            print(f"  [cached] {name} lut={done[name]['lut']} test={done[name]['test_rmse']:.4f}", flush=True)
            continue
        ckpt = args.sweep_dir / "pareto" / name
        model = keras.models.load_model(ckpt)
        comb = comb_trace(*trace_model(model))
        n = min(args.n_exact, len(yte))
        y_k_sub = predict(model, xte[:n])
        y_hw = comb.predict(xte[:n].reshape(n, -1).astype(np.float64))[:, 0]
        bit_exact = bool(np.array_equal(y_k_sub, y_hw))
        max_diff = float(np.max(np.abs(y_k_sub - y_hw)))
        out = rtl_base / ckpt.stem
        if out.exists():
            shutil.rmtree(out)
        rtl = RTLModel(comb, "pileup", out, latency_cutoff=CLOCK_NS, clock_period=CLOCK_NS)
        rtl.write()
        stages = len(rtl._pipe.solutions)
        hw = yosys_synth(out / "src", "pileup", has_mem=has_mem or (out / "src" / "memfiles").exists())
        row = {
            "model": name,
            "ebops": info["ebops"],
            "val_rmse": info["val"],
            "test_rmse": info["test"],
            "test_ci": info["test_ci"],
            "bit_exact": bit_exact,
            "max_diff": max_diff,
            "da4ml_cost": float(comb.cost),
            "stages": stages,
            "latency_ns": stages * CLOCK_NS,
            **hw,
        }
        print(f"  {name}: lut={row['lut']:,} ff={row['ff']:,} lat={row['latency_ns']:.0f}ns "
              f"val={row['val_rmse']:.4f} test={row['test_rmse']:.4f} exact={bit_exact}", flush=True)
        with open(synth_path, "a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
