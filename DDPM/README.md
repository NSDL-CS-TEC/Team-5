# Toy DDPM vs DDIM on a 2D mixture of Gaussians

We create a small, CPU-friendly diffusion model: it learns an 8-Gaussian ring in 2D, then we generate samples with
DDPM (ancestral, random) and DDIM (deterministic) using different numbers of steps.

## Files
| File | What it does |
|---|---|
| `diffusion.py` | Dataset, noise schedule, MLP denoiser `eps_theta(x_t, t)`, training loop, both samplers, metrics |
| `train.py` | Trains the model (~8000 steps, ~38k parameters), saves `results/model.pt`, `forward_process.png`, `loss.png` |
| `sample.py` | Runs both samplers for 2 to 1000 steps, saves plots and `results/metrics.json` |

Both scripts use `# %%` cells, so they run as plain scripts (`python train.py && python sample.py`) or
cell-by-cell in Jupyter / VS Code. `train.ipynb` and `sample.ipynb` are the same code as notebooks.

## Setup in one paragraph
- **Forward noising:** `x_t = sqrt(abar_t)·x_0 + sqrt(1-abar_t)·noise`, linear betas 1e-4 to 0.02, T = 1000.
- **Denoiser:** MLP (3 hidden layers of 128, SiLU) that gets `x_t` plus a sinusoidal embedding of `t`, and predicts the noise.
- **Loss:** mean squared error between the true and predicted noise.
- **Few-step sampling:** we pick evenly spaced timesteps out of the 1000 and jump between them.
  DDPM's step sizes are recomputed for each jump, so it stays a valid sampler at any step count.

## Results (5000 samples per run, mean of 3 sampling seeds)

![samples](results/samples_by_steps.png)
![metrics](results/metrics_vs_steps.png)

Same starting noise, DDIM at different step counts (colour = angle of the starting point's final position; the 50 and 1000-step panels are almost identical):

![ddim](results/ddim_same_noise.png)

| Steps | DDPM quality % | DDIM quality % | DDPM SW1 | DDIM SW1 |
|---:|---:|---:|---:|---:|
| 2 | 13.5 | 13.7 | 1.048 | 1.049 |
| 5 | 29.3 | 32.5 | 0.345 | 0.308 |
| 10 | 79.5 | 79.9 | 0.081 | 0.084 |
| 20 | 91.1 | 90.0 | 0.054 | 0.049 |
| 50 | 95.3 | 92.6 | 0.042 | 0.040 |
| 100 | 96.7 | 93.6 | 0.036 | 0.038 |
| 250 | 96.6 | 94.1 | 0.024 | 0.037 |
| 1000 | 96.8 | 94.3 | 0.037 | 0.037 |



