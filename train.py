import argparse
import json
import os
import re
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import jax
import keras
import numpy as np

jax.config.update("jax_default_matmul_precision", "highest")
from hgq.config import LayerConfigScope, QuantizerConfigScope
from hgq.layers import QDense, QSum
from hgq.layers.table import QDenseT
from hgq.utils.sugar import BetaScheduler, FreeEBOPs, ParetoFront

from baselines import rmse, run_bootstrap_ci
from data import load_memmap, split_runs

SCALE = np.array([1 / 64, 256, 256, 1 / 64], np.float16)
MASKS = {
    "all": np.array([1, 1, 1, 1], np.float16),
    "xyntrk": np.array([0, 1, 1, 1], np.float16),
    "zntrk": np.array([1, 0, 0, 1], np.float16),
    "ntrk": np.array([0, 0, 0, 1], np.float16),
}


class Batches(keras.utils.PyDataset):
    def __init__(self, x, y, batch_size=8192, seed=0, shuffle=True, block=64):
        super().__init__()
        self.shuffle = shuffle
        self.block = block if shuffle else batch_size
        self.blocks_per_batch = max(1, batch_size // self.block)
        self.bs = self.blocks_per_batch * self.block
        self.n_blocks = len(y) // self.block
        n = self.n_blocks * self.block
        self.x = x[:n].reshape(self.n_blocks, self.block, *x.shape[1:])
        self.y = y[:n].reshape(self.n_blocks, self.block)
        self.rng = np.random.default_rng(seed)
        self.perm = self.rng.permutation(self.n_blocks) if shuffle else np.arange(self.n_blocks)

    def __len__(self):
        return self.n_blocks // self.blocks_per_batch

    def __getitem__(self, i):
        s = i * self.blocks_per_batch
        j = self.perm[s:s + self.blocks_per_batch]
        xb = self.x[j].reshape(self.bs, *self.x.shape[2:])
        yb = self.y[j].reshape(self.bs)
        return xb, yb

    def on_epoch_end(self):
        if self.shuffle:
            self.perm = self.rng.permutation(self.n_blocks)


def load_split_arrays(split, fold, k, mask_name, clip_xy=16.0):
    x_mm, mu_mm, run_mm = load_memmap()
    tr_r, va_r, te_r = split_runs(split, fold)
    run_arr = np.asarray(run_mm)
    mu_arr = np.asarray(mu_mm)
    scale = (SCALE * MASKS[mask_name]).astype(np.float16)

    def extract(runs):
        idx = np.flatnonzero(np.isin(run_arr, runs))
        x = np.empty((len(idx), k, 4), dtype=np.float16)
        for i in range(0, len(idx), 500_000):
            sl = idx[i:i + 500_000]
            chunk = np.asarray(x_mm[sl, :k, :], dtype=np.float16)
            chunk *= scale
            if clip_xy is not None:
                chunk[:, :, 1:3] = np.clip(chunk[:, :, 1:3], -clip_xy, clip_xy)
            x[i:i + len(sl)] = chunk
        return x, mu_arr[idx].copy(), run_arr[idx].copy()

    return extract(tr_r), extract(va_r), extract(te_r)


def build_float(k, width, pool):
    inp = keras.Input((k, 4))
    h = keras.layers.Dense(width, activation="relu")(inp)
    h = keras.layers.Dense(width, activation="relu")(h)
    if pool == "summax":
        h = keras.ops.concatenate([keras.ops.sum(h, axis=1), keras.ops.max(h, axis=1)], axis=-1)
    else:
        h = keras.ops.sum(h, axis=1)
    h = keras.layers.Dense(width, activation="relu")(h)
    return keras.Model(inp, keras.layers.Dense(1)(h))


def build_hgq(k, width, lut_mode=False):
    with (
        QuantizerConfigScope(place="all", default_q_type="kbi", overflow_mode="SAT_SYM"),
        QuantizerConfigScope(place="datalane", default_q_type="kif", overflow_mode="WRAP"),
        LayerConfigScope(enable_ebops=True, beta0=1e-7),
    ):
        inp = keras.Input((k, 4))
        if lut_mode:
            h = QDenseT(width, activation="relu")(inp)
            h = QSum(axes=1)(h)
            h = QDense(width, activation="relu")(h)
            out = QDense(1)(h)
        else:
            h = QDense(width, activation="relu")(inp)
            h = QDense(width, activation="relu")(h)
            h = QSum(axes=1)(h)
            h = QDense(width, activation="relu")(h)
            out = QDense(1)(h)
        return keras.Model(inp, out)


def predict(model, x, bs=16384):
    return np.concatenate([np.asarray(model(x[i:i + bs], training=False))[:, 0] for i in range(0, len(x), bs)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["float", "hgq", "hgqlut"], required=True)
    ap.add_argument("--split", default="main")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--k", type=int, default=48)
    ap.add_argument("--mask", choices=list(MASKS), default="all")
    ap.add_argument("--pool", choices=["sum", "summax"], default="sum")
    ap.add_argument("--b0", type=float, default=1e-8)
    ap.add_argument("--b1", type=float, default=1e-2)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--bs", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--teacher", default=None)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    out = Path("results") / args.name
    out.mkdir(parents=True, exist_ok=True)
    (xtr, ytr, rtr), (xva, yva, rva), (xte, yte, rte) = load_split_arrays(args.split, args.fold, args.k, args.mask)
    print(f"[{args.name}] train={len(ytr):,} val={len(yva):,} test={len(yte):,} shape={xtr.shape[1:]}", flush=True)

    ytr_target = ytr
    if args.teacher:
        teacher = keras.models.load_model(args.teacher)
        t_pred = predict(teacher, xtr)
        ytr_target = (args.alpha * t_pred + (1.0 - args.alpha) * ytr).astype(np.float32)
        print(f"Distilling from {args.teacher} (alpha={args.alpha})", flush=True)

    keras.utils.set_random_seed(args.seed)
    if args.mode == "float":
        model = build_float(args.k, args.width, args.pool)
        lr_val = args.lr or 3e-3
        lr = keras.optimizers.schedules.CosineDecay(lr_val, args.epochs * (len(ytr) // args.bs))
        callbacks = [
            keras.callbacks.ModelCheckpoint(str(out / "best.keras"), monitor="val_loss", save_best_only=True),
        ]
    else:
        model = build_hgq(args.k, args.width, lut_mode=(args.mode == "hgqlut"))
        lr = args.lr or 2e-3
        callbacks = [
            FreeEBOPs(),
            BetaScheduler(lambda e: args.b0 * (args.b1 / args.b0) ** (e / max(1, args.epochs - 1))),
            ParetoFront(str(out / "pareto"), ["val_mse", "ebops"], [-1, -1]),
        ]

    model.summary()
    model.compile(keras.optimizers.Adam(lr), loss="mse", metrics=["mse"])
    hist = model.fit(
        Batches(xtr, ytr_target, batch_size=args.bs, seed=args.seed, shuffle=True),
        epochs=args.epochs,
        validation_data=Batches(xva, yva, batch_size=16384, seed=0, shuffle=False),
        callbacks=callbacks,
        verbose=2,
    )
    model.save(out / "last.keras")

    summary = {"args": vars(args), "history": {k: [float(v) for v in vs] for k, vs in hist.history.items()}}
    if args.mode == "float":
        for tag in ["best", "last"]:
            m = keras.models.load_model(out / f"{tag}.keras")
            pv, pt = predict(m, xva), predict(m, xte)
            vr, vci = run_bootstrap_ci(pv, yva, rva)
            tr, tci = run_bootstrap_ci(pt, yte, rte)
            summary[tag] = {"val_rmse": vr, "val_ci": vci, "test_rmse": tr, "test_ci": tci}
            print(f"[{args.name}] {tag}: val={vr:.4f} test={tr:.4f} [{tci[0]:.3f}, {tci[1]:.3f}]", flush=True)
    else:
        pareto = {}
        for p in sorted((out / "pareto").glob("*.keras")):
            c = keras.models.load_model(p)
            pv, pt = predict(c, xva), predict(c, xte)
            vr = rmse(pv, yva)
            tr, tci = run_bootstrap_ci(pt, yte, rte)
            eb = int(re.search(r"ebops=(\d+)", p.name).group(1))
            pareto[p.name] = {"ebops": eb, "val": vr, "test": tr, "test_ci": tci}
            print(f"  {p.name}: ebops={eb} val={vr:.4f} test={tr:.4f} [{tci[0]:.3f}, {tci[1]:.3f}]", flush=True)
        summary["pareto"] = pareto
    json.dump(summary, open(out / "result.json", "w"), indent=1)


if __name__ == "__main__":
    main()
