# Minimal Transformer Encoder (NumPy only): attention checks and scaling

A transformer encoder built **from scratch with NumPy**. It uses no PyTorch, TensorFlow or JAX, no `nn.MultiheadAttention`,
and no pre-built transformer code. It is forward-pass only (inference), so there is no autograd and no training loop.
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

## Benchmark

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

## Note: why O(T²), and what sparsity changes

**Dense attention is quadratic.** Every one of the T queries is compared with all T keys, so the score matrix has T×T entries per head. Doubling T makes it 4× bigger. The memory measurements show this clearly: from T=4096 to 8192, dense memory grew 3.9× (272 → 1056 MB), and 1056 MB is almost exactly one float32 score matrix (4 heads × 8192² × 4 bytes = 1024 MB; the softmax is done in place, so only one copy exists). Time grew 3.5× over the same step (493 → 1746 ms). The fitted time exponent over T >= 1024 is about 1.7, below 2, because the projections and feed-forward layers cost only O(T) and still take a visible share of the time; their share shrinks as T grows, so the curve keeps bending towards T².

**A mask alone does not make attention cheaper.** `local_masked` and `dense_causal` build the same T×T matrix and just set some entries to -inf, so their time and memory follow the dense curve (slightly slower, because of the extra masking pass). Causal masking is about correctness, not speed.

**Real sparsity changes the exponent.** `local_sparse` only computes the keys near each query (w=64), working in blocks so each query sees about 3w candidate keys instead of T. Time and memory grow linearly: both fitted exponents are about 1.0, so doubling T doubles the cost. At T=8192 it is about 4.6× faster (379 vs 1746 ms) and uses about 11× less memory (94 vs 1056 MB). There is no gain at T <= 512, where fixed overheads dominate; memory starts to win around T=1024 and time around T=2048. The time speed-up is smaller than the memory saving because the projections and feed-forward layers cost the same in both variants, and because the block scheme computes 3w = 192 scores per query, not just the 129 that are kept.

**Trade-off.** A local window cannot connect distant tokens in a single layer. A stack of L layers can still reach about L·w positions, and models like Longformer or BigBird add a few global tokens to cover long range.

**Caveats.** Measured with NumPy on one CPU core, float32, one block, forward pass only, B=1; absolute numbers will differ on your machine, but the exponents should not. Memory is the peak amount of NumPy array memory allocated during one forward pass (via `tracemalloc`), not total process memory.
