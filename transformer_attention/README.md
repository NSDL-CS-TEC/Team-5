# Minimal Transformer Encoder (using NumPy)

The first phase of the complete homework asked us to create a transformer encoder built from scratch with NumPy and no pre-built transformer code. It is forward-pass only (inference), so there is no autograd and no training loop.
Tests check the attention maths, and a benchmark compares dense attention against a local-window sparse pattern.

## What is in this repo

| Deliverable | Where |
|---|---|
| Multi-head self-attention (dense) + local-window sparse attention | `src/mini_transformer/attention.py` |
| Pre-LN transformer block, LayerNorm, GELU, FFN, encoder stack | `src/mini_transformer/block.py` |
| Unit tests (31) | `tests/test_attention.py`, `tests/test_block.py` |
| Independent loop-based reference used by the tests | `tests/reference.py` |
| Benchmark script | `benchmarks/bench_scaling.py` |
| Benchmark table + plot | `results/benchmark.md`, `results/benchmark.csv`, `results/scaling.png` |
| Step-by-step demo (notebook) | `notebooks/demo.ipynb` |
| Short note (below) | this file |

## How to run

```bash
pip install -r requirements.txt          # numpy, pytest, matplotlib (+ jupyter for the notebook)
python -m pytest -q                      # unit tests
python benchmarks/bench_scaling.py       # full benchmark, rewrites results/
python benchmarks/bench_scaling.py --quick
```

## What the tests check

* **Correctness:** the vectorised attention matches a slow, obviously-correct oracle written with plain Python loops (`tests/reference.py`), for full, causal and band masks.
* **Row-stochastic:** every attention row is >= 0 and sums to 1 (dense, causal, padding mask, local window). Softmax is also checked for numerical stability with large inputs.
* **Causality:** weights above the diagonal are exactly 0, and changing future tokens does not change past outputs. The same test without a mask fails on purpose, so we know the test can detect leaks.
* **Sparse = dense with a band mask:** `LocalWindowSelfAttention` gives the same outputs and weights as dense attention with a band mask, for several window sizes, causal and non-causal, and for lengths that are not a multiple of the window.
* **Pre-LN block:** if both sub-layers output zero, the block returns its input unchanged, which confirms LayerNorm is applied *before* each sub-layer and not on the residual path. LayerNorm and GELU have their own sanity tests.

## Benchmark obtained

Config: B=1, d_model=128, heads=4, d_ff=512, window w=64, float32, 1 pre-LN block, forward only, NumPy 2.5.4

**Time per forward (ms, median)**

| T | dense | dense_causal | local_masked | local_sparse |
|---|---|---|---|---|
| 256 | 10.6 | 10.8 | 9.7 | 10.1 |
| 512 | 24.3 | 24.4 | 24.9 | 23.2 |
| 1024 | 54.0 | 52.6 | 51.0 | 46.8 |
| 2048 | 163.2 | 187.5 | 155.7 | 87.4 |
| 4096 | 493.3 | 563.8 | 528.8 | 185.8 |
| 8192 | 1745.8 | 1866.0 | 2041.4 | 378.8 |

**Peak extra memory (MB)**

| T | dense | dense_causal | local_masked | local_sparse |
|---|---|---|---|---|
| 256 | 2.4 | 2.4 | 2.4 | 3.0 |
| 512 | 6.0 | 6.0 | 6.0 | 5.9 |
| 1024 | 20.0 | 20.0 | 20.0 | 11.7 |
| 2048 | 72.0 | 72.0 | 72.0 | 23.5 |
| 4096 | 272.0 | 280.0 | 280.0 | 46.9 |
| 8192 | 1056.0 | 1104.0 | 1104.0 | 93.7 |

**Fitted exponents (log-log slope, T >= 1024):** time ~ T^a, memory ~ T^b

| variant | a (time) | b (memory) | what it is |
|---|---|---|---|
| dense | 1.66 | 1.91 | full attention |
| dense_causal | 1.70 | 1.93 | full attention + causal mask |
| local_masked | 1.77 | 1.93 | band mask (w=64) on a dense T x T matrix |
| local_sparse | 1.01 | 1.00 | true banded attention (w=64), no T x T matrix |

`dense_causal` and `local_masked` are dense attention plus a mask. `local_sparse` is the real banded implementation.

![scaling](results/scaling.png)
