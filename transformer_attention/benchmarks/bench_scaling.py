import argparse, csv, json, pathlib, statistics, subprocess, sys, time, tracemalloc

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

D_MODEL, N_HEADS, D_FF, WINDOW, BATCH = 128, 4, 512, 64, 1
VARIANTS = ["dense", "dense_causal", "local_masked", "local_sparse"]
DESCR = {
    "dense": "full attention",
    "dense_causal": "full attention + causal mask",
    "local_masked": f"band mask (w={WINDOW}) on a dense T x T matrix",
    "local_sparse": f"true banded attention (w={WINDOW}), no T x T matrix",
}


def worker(variant, T, repeats):
    from mini_transformer import PreLNBlock, MultiHeadSelfAttention, LocalWindowSelfAttention, causal_mask, local_mask
    attn = (LocalWindowSelfAttention(D_MODEL, N_HEADS, WINDOW) if variant == "local_sparse"
            else MultiHeadSelfAttention(D_MODEL, N_HEADS))
    blk = PreLNBlock(D_MODEL, N_HEADS, D_FF, attn=attn)
    x = np.random.default_rng(0).standard_normal((BATCH, T, D_MODEL)).astype(np.float32)
    mask = {"dense_causal": lambda: causal_mask(T),
            "local_masked": lambda: local_mask(T, WINDOW)}.get(variant, lambda: None)()

    blk(x[:, :32], mask=None if mask is None else mask[:32, :32])        

    tracemalloc.start()                                                  # memo
    base, _ = tracemalloc.get_traced_memory()
    blk(x, mask=mask)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    times = []                                                           # time
    for _ in range(repeats):
        t0 = time.perf_counter(); blk(x, mask=mask); times.append(time.perf_counter() - t0)
    print(json.dumps({"variant": variant, "T": T, "time_ms": 1000 * statistics.median(times),
                      "peak_mem_mb": (peak - base) / 2**20}))


def run_all(seq_lens, repeats):
    rows = []
    for T in seq_lens:
        for v in VARIANTS:
            out = subprocess.run([sys.executable, __file__, "--worker", v, str(T), "--repeats", str(repeats)],
                                 capture_output=True, text=True)
            if out.returncode != 0:
                print(f"  {v:13s} T={T:6d}  FAILED: {out.stderr.strip().splitlines()[-1][:80]}")
                continue
            r = json.loads(out.stdout.strip().splitlines()[-1])
            rows.append(r)
            print(f"  {v:13s} T={T:6d}  {r['time_ms']:9.1f} ms  {r['peak_mem_mb']:9.1f} MB")
    return rows


def fit_slopes(rows):
    """Fit time ~ T^a and memory ~ T^b on T >= 1024 (log-log least squares)."""
    out = {}
    for v in VARIANTS:
        g = [r for r in rows if r["variant"] == v and r["T"] >= 1024]
        lt = np.log([r["T"] for r in g])
        out[v] = (np.polyfit(lt, np.log([r["time_ms"] for r in g]), 1)[0],
                  np.polyfit(lt, np.log([r["peak_mem_mb"] for r in g]), 1)[0])
    return out


def write_outputs(rows, outdir):
    outdir.mkdir(exist_ok=True)
    with open(outdir / "benchmark.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["variant", "T", "time_ms", "peak_mem_mb"])
        wr.writeheader(); wr.writerows(rows)
    lookup = {(r["variant"], r["T"]): r for r in rows}
    Ts = sorted({r["T"] for r in rows})
    lines = [f"Config: B={BATCH}, d_model={D_MODEL}, heads={N_HEADS}, d_ff={D_FF}, window w={WINDOW}, "
             f"float32, 1 pre-LN block, forward only, NumPy {np.__version__}\n"]
    for key, label in (("time_ms", "Time per forward (ms, median)"), ("peak_mem_mb", "Peak extra memory (MB)")):
        lines += [f"**{label}**\n", "| T | " + " | ".join(VARIANTS) + " |", "|---|" + "---|" * len(VARIANTS)]
        for T in Ts:
            lines.append(f"| {T} | " + " | ".join(f"{lookup[(v, T)][key]:.1f}" if (v, T) in lookup else "-" for v in VARIANTS) + " |")
        lines.append("")
    sl = fit_slopes(rows)
    lines += ["**Fitted exponents (log-log slope, T >= 1024):** time ~ T^a, memory ~ T^b\n",
              "| variant | a (time) | b (memory) | what it is |", "|---|---|---|---|"]
    lines += [f"| {v} | {sl[v][0]:.2f} | {sl[v][1]:.2f} | {DESCR[v]} |" for v in VARIANTS]
    (outdir / "benchmark.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for v in VARIANTS:
            g = [r for r in rows if r["variant"] == v]
            ax[0].loglog([r["T"] for r in g], [r["time_ms"] for r in g], "o-", label=v)
            ax[1].loglog([r["T"] for r in g], [r["peak_mem_mb"] for r in g], "o-", label=v)
        for a, t, y in zip(ax, ("Time per forward", "Peak extra memory"), ("ms", "MB")):
            a.set_xlabel("sequence length T"); a.set_ylabel(y); a.set_title(t); a.grid(True, which="both", alpha=.3)
        ax[0].legend(); fig.tight_layout(); fig.savefig(outdir / "scaling.png", dpi=130)
    except ImportError:
        print("(matplotlib not installed: skipped plot)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=2, metavar=("VARIANT", "T"))
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seq-lens", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096, 8192])
    a = ap.parse_args()
    if a.worker:
        worker(a.worker[0], int(a.worker[1]), a.repeats)
    else:
        write_outputs(run_all([256, 512, 1024, 2048] if a.quick else a.seq_lens, 3 if a.quick else a.repeats), ROOT / "results")
