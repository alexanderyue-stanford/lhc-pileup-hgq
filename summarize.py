import json
import statistics
from pathlib import Path

R = Path("results")
base = json.load(open(R / "baselines.json"))
print("=== BASELINES ===")
for sp in ["main", "time", "time_rev"]:
    b = base[sp]
    print(f"  {sp:8s}: mean={b['mean']['rmse']:.3f}  npv_lin={b['npv_linear']['rmse']:.3f} [{b['npv_linear']['ci'][0]:.2f},{b['npv_linear']['ci'][1]:.2f}]  npv_lut={b['npv_lut']['rmse']:.3f}  oracle={b['oracle_train_prior']['rmse']:.3f}")
cvb = base["cv"]
for k in ["mean", "npv_linear", "npv_lut", "oracle_train_prior"]:
    v = [f[k]["rmse"] for f in cvb]
    print(f"  cv {k:18s}: {statistics.mean(v):.3f} +- {statistics.stdev(v):.3f}")

print("\n=== FLOAT MODELS ===")
for p in sorted(R.glob("float_*/result.json")):
    r = json.load(open(p))
    vl = r["history"]["val_loss"]
    bep = vl.index(min(vl)) + 1
    b, l = r["best"], r["last"]
    print(f"  {p.parent.name:22s} ep={bep:2d}/{len(vl)} val={b['val_rmse']:.4f} test={b['test_rmse']:.4f} [{b['test_ci'][0]:.3f},{b['test_ci'][1]:.3f}] last={l['test_rmse']:.4f} (vl {min(vl):.2f}->{vl[-1]:.2f})")

cv_best = [json.load(open(R / f"float_cv{i}/result.json"))["best"]["test_rmse"] for i in range(5) if (R / f"float_cv{i}/result.json").exists()]
if len(cv_best) == 5:
    npv_cv = [f["npv_linear"]["rmse"] for f in cvb]
    orc_cv = [f["oracle_train_prior"]["rmse"] for f in cvb]
    diffs = [a - b for a, b in zip(cv_best, npv_cv)]
    gap = [(n - a) / (n - o) for a, n, o in zip(cv_best, npv_cv, orc_cv)]
    print(f"  FLOAT 5-FOLD CV: {statistics.mean(cv_best):.3f} +- {statistics.stdev(cv_best):.3f} (diff={statistics.mean(diffs):.3f} +- {statistics.stdev(diffs):.3f}, per-fold={[round(d,3) for d in diffs]}, gap_closed={statistics.mean(gap)*100:.1f}%)")

print("\n=== HARDWARE FRONTS ===")
for p in sorted(R.glob("hgq*/synth.jsonl")):
    print(f"--- {p.parent.name} ---")
    rows = sorted([json.loads(l) for l in open(p)], key=lambda x: x["lut"])
    for x in rows:
        if x["lut"] == 0:
            continue
        print(f"  LUT={x['lut']:6d} FF={x['ff']:5d} lat={x['latency_ns']:2.0f}ns val={x['val_rmse']:.4f} test={x['test_rmse']:.4f} [{x['test_ci'][0]:.3f},{x['test_ci'][1]:.3f}] ex={x['bit_exact']} md={x['max_diff']:.1e}")
