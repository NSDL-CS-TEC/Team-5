Config: B=1, d_model=128, heads=4, d_ff=512, window w=64, float32, 1 pre-LN block, forward only.

**Time per forward (ms, median)**

| T | dense | dense_causal | local_masked | local_sparse |
|---|---|---|---|---|
| 256 | 3.2 | 3.5 | 3.4 | 3.5 |
| 512 | 8.6 | 9.1 | 9.2 | 6.8 |
| 1024 | 27.2 | 29.1 | 30.1 | 15.6 |
| 2048 | 96.7 | 102.5 | 106.7 | 31.1 |
| 4096 | 352.8 | 392.0 | 415.1 | 75.9 |
| 8192 | 1262.5 | 1374.6 | 1526.5 | 141.0 |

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
| dense | 1.85 | 1.91 | full attention |
| dense_causal | 1.86 | 1.93 | full attention + causal mask |
| local_masked | 1.90 | 1.93 | band mask (w=64) on a dense T x T matrix |
| local_sparse | 1.08 | 1.00 | true banded attention (w=64), no T x T matrix |
