import json
import os
import random
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import awkward as ak
import numpy as np
import uproot

RECORD_JSON = Path(os.environ.get("PILEUP_RECORD_JSON", "data/record_80001.json"))
PROC = Path(os.environ.get("PILEUP_PROC", "data/proc"))
OUT = Path(os.environ.get("PILEUP_DATA", "data/dataset"))
MAX_VTX = 48
FILES_PER_RUN = 2

V = "PrimaryVerticesAuxDyn."
E = "EventInfoAuxDyn."
BRANCHES = [
    V + "x", V + "y", V + "z", V + "vertexType", V + "trackParticleLinks",
    E + "beamPosX", E + "beamPosY", E + "beamPosZ",
    E + "actualInteractionsPerCrossing", E + "runNumber",
]


def load_index():
    if not RECORD_JSON.exists():
        RECORD_JSON.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve("https://opendata.cern.ch/api/records/80001", RECORD_JSON)
    rec = json.load(open(RECORD_JSON))
    runs = {}
    for fi in rec["metadata"]["_file_indices"]:
        m = re.search(r"Run_(\d+)", fi["key"])
        if m:
            runs[m.group(1)] = [f["uri"] for f in fi["files"]]
    return dict(sorted(runs.items()))


def process_one(job):
    run, idx, uri = job
    out = PROC / f"{run}_{idx}.npz"
    if out.exists():
        return run, idx, "cached", 0
    for attempt in range(4):
        try:
            with uproot.open(uri, handler=uproot.source.xrootd.XRootDSource) as rf:
                a = rf["CollectionTree"].arrays(BRANCHES)
            good = a[V + "vertexType"] > 0
            ntrk = ak.num(a[V + "trackParticleLinks"], axis=2)[good]
            feats = [
                a[V + "z"][good] - a[E + "beamPosZ"],
                a[V + "x"][good] - a[E + "beamPosX"],
                a[V + "y"][good] - a[E + "beamPosY"],
                ntrk,
            ]
            order = ak.argsort(ntrk, ascending=False)
            cols = [ak.to_numpy(ak.fill_none(ak.pad_none(f[order], MAX_VTX, clip=True), 0)) for f in feats]
            x = np.stack(cols, -1).astype(np.float16)
            mu = ak.to_numpy(a[E + "actualInteractionsPerCrossing"]).astype(np.float32)
            rn = ak.to_numpy(a[E + "runNumber"]).astype(np.int32)
            keep = mu > 0
            tmp = out.with_suffix(".tmp.npz")
            np.savez(tmp, x=x[keep], mu=mu[keep], run=rn[keep], dropped=np.int64((~keep).sum()))
            tmp.rename(out)
            return run, idx, "ok", int(keep.sum())
        except Exception as e:
            if attempt == 3:
                return run, idx, f"FAIL: {e}", 0
            time.sleep(5 * (attempt + 1))


def build_dataset(jobs):
    OUT.mkdir(parents=True, exist_ok=True)
    files = [PROC / f"{r}_{i}.npz" for r, i, _ in jobs]
    counts = []
    dropped = 0
    run_stats = {}
    for (r, i, _), fp in zip(jobs, files):
        d = np.load(fp)
        n = len(d["mu"])
        counts.append(n)
        dropped += int(d["dropped"]) if "dropped" in d else 0
        if n > 0:
            s = run_stats.setdefault(int(r), {"files": 0, "events": 0, "mu_sum": 0.0, "mu_min": 1e9, "mu_max": 0.0})
            s["files"] += 1
            s["events"] += n
            s["mu_sum"] += float(d["mu"].sum())
            s["mu_min"] = min(s["mu_min"], float(d["mu"].min()))
            s["mu_max"] = max(s["mu_max"], float(d["mu"].max()))
    total = sum(counts)
    print(f"Assembling {total:,} events ({dropped:,} dropped mu<=0) from {len(files)} files...", flush=True)

    x_mm = np.lib.format.open_memmap(OUT / "x.npy", mode="w+", dtype=np.float16, shape=(total, MAX_VTX, 4))
    mu_mm = np.lib.format.open_memmap(OUT / "mu.npy", mode="w+", dtype=np.float32, shape=(total,))
    run_mm = np.lib.format.open_memmap(OUT / "run.npy", mode="w+", dtype=np.int32, shape=(total,))
    pos = 0
    for fp, n in zip(files, counts):
        if n == 0:
            continue
        d = np.load(fp)
        x_mm[pos:pos + n] = d["x"]
        mu_mm[pos:pos + n] = d["mu"]
        run_mm[pos:pos + n] = d["run"]
        pos += n
    x_mm.flush()
    mu_mm.flush()
    run_mm.flush()

    meta = {
        "total_events": total,
        "dropped_mu_le_0": dropped,
        "num_files": len(files),
        "num_runs": len(run_stats),
        "runs": {
            str(r): {
                "files": v["files"],
                "events": v["events"],
                "mu_mean": round(v["mu_sum"] / v["events"], 3),
                "mu_min": round(v["mu_min"], 3),
                "mu_max": round(v["mu_max"], 3),
            }
            for r, v in sorted(run_stats.items())
        },
    }
    json.dump(meta, open(OUT / "meta.json", "w"), indent=1)
    print(f"Saved dataset to {OUT}: {total:,} events across {len(run_stats)} runs.", flush=True)


def main():
    PROC.mkdir(parents=True, exist_ok=True)
    runs = load_index()
    rng = random.Random(0)
    jobs = []
    for run, uris in runs.items():
        idxs = rng.sample(range(len(uris)), min(FILES_PER_RUN, len(uris)))
        for i in idxs:
            jobs.append((run, i, uris[i]))
    print(f"Fetching {len(jobs)} files across {len(runs)} runs with 12 XRootD workers...", flush=True)
    t0 = time.time()
    done = 0
    fails = []
    with ThreadPoolExecutor(12) as ex:
        futs = [ex.submit(process_one, j) for j in jobs]
        for fut in as_completed(futs):
            r, i, st, n = fut.result()
            done += 1
            if st.startswith("FAIL"):
                fails.append((r, i, st))
                print(f"[{done}/{len(jobs)}] {r}_{i} {st}", flush=True)
            elif done % 20 == 0 or done == len(jobs):
                print(f"[{done}/{len(jobs)}] elapsed {time.time()-t0:.1f}s (last {r}_{i}: {st}, {n} ev)", flush=True)
    if fails:
        print(f"FAILED {len(fails)} files:", fails)
        raise SystemExit(1)
    build_dataset(jobs)


def get_runs():
    meta = json.load(open(OUT / "meta.json"))
    return sorted(int(r) for r, v in meta["runs"].items() if 5.0 <= v["mu_mean"] <= 50.0)


def split_runs(mode="main", fold=0):
    runs = get_runs()
    if mode == "main":
        p = np.random.default_rng(0).permutation(runs)
        n_te = round(len(runs) * 0.15)
        n_va = round(len(runs) * 0.15)
        return p[:len(runs) - n_va - n_te], p[len(runs) - n_va - n_te:len(runs) - n_te], p[len(runs) - n_te:]
    if mode.startswith("scale_"):
        n_tr = int(mode.split("_")[1])
        p = np.random.default_rng(0).permutation(runs)
        n_te = round(len(runs) * 0.15)
        n_va = round(len(runs) * 0.15)
        return p[:n_tr], p[len(runs) - n_va - n_te:len(runs) - n_te], p[len(runs) - n_te:]
    if mode == "cv":
        folds = np.array_split(np.random.default_rng(1).permutation(runs), 5)
        te = folds[fold]
        rest = np.random.default_rng(2).permutation([r for r in runs if r not in set(te)])
        n_va = round(len(rest) / 6)
        return rest[n_va:], rest[:n_va], te
    if mode == "time":
        mid = len(runs) // 2
        tr_all = np.array(runs[:mid])
        te = np.array(runs[mid:])
        p = np.random.default_rng(3).permutation(tr_all)
        n_va = round(len(p) * 0.2)
        return p[n_va:], p[:n_va], te
    if mode == "time_rev":
        mid = len(runs) // 2
        tr_all = np.array(runs[mid:])
        te = np.array(runs[:mid])
        p = np.random.default_rng(3).permutation(tr_all)
        n_va = round(len(p) * 0.2)
        return p[n_va:], p[:n_va], te
    raise ValueError(f"unknown split mode: {mode}")


def load_memmap():
    return (
        np.load(OUT / "x.npy", mmap_mode="r"),
        np.load(OUT / "mu.npy", mmap_mode="r"),
        np.load(OUT / "run.npy", mmap_mode="r"),
    )


if __name__ == "__main__":
    main()
