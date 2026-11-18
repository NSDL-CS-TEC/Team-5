
import torch, numpy as np, matplotlib.pyplot as plt, json
from diffusion import *

sched = Schedule(T=1000)
model = MLPDenoiser().to(DEVICE)
model.load_state_dict(torch.load("results/model.pt", map_location=DEVICE))
model.eval()

centers = mode_centers()
real = make_dataset(5000, seed=123)           
STEPS = [2, 5, 10, 20, 50, 100, 250, 1000]
N, SEEDS = 5000, [0, 1, 2]

samplers = {
    "DDPM (ancestral)":   lambda n, s, seed: ddpm_sample(model, sched, n, s, seed),
    "DDIM (eta=0)":       lambda n, s, seed: ddim_sample(model, sched, n, s, eta=0.0, seed=seed),
}


fig, axs = plt.subplots(len(samplers), len(STEPS), figsize=(2.2 * len(STEPS), 2.4 * len(samplers)))
for r, (name, fn) in enumerate(samplers.items()):
    for c, s in enumerate(STEPS):
        x = fn(2000, s, 0)
        axs[r, c].scatter(x[:, 0], x[:, 1], s=1.5, alpha=0.5)
        axs[r, c].scatter(centers[:, 0], centers[:, 1], marker="x", c="red", s=12, lw=0.8)
        axs[r, c].set_xlim(-4, 4); axs[r, c].set_ylim(-4, 4); axs[r, c].set_aspect("equal")
        axs[r, c].set_xticks([]); axs[r, c].set_yticks([])
        if r == 0: axs[r, c].set_title(f"{s} steps")
    axs[r, 0].set_ylabel(name, fontsize=8)
plt.tight_layout(); plt.savefig("results/samples_by_steps.png", dpi=150); plt.show()



results = {}
for name, fn in samplers.items():
    rows = []
    for s in STEPS:
        m = np.array([[*quality_diversity(x := fn(N, s, seed), centers), sliced_wasserstein(x, real)]
                      for seed in SEEDS])
        rows.append(m.mean(0).tolist() + m.std(0).tolist())
        print(f"{name:18s} steps={s:4d}  quality={m[:,0].mean():5.1f}%  coverage={m[:,1].mean():.1f}/8  "
              f"balance={m[:,2].mean():.3f}  SW1={m[:,3].mean():.3f}")
    results[name] = rows
ref = [*quality_diversity(real, centers), sliced_wasserstein(make_dataset(5000, seed=7), real)]
json.dump({"steps": STEPS, "results": results, "real_reference": ref},
          open("results/metrics.json", "w"), indent=1)


titles = ["Quality: % samples inside a mode (↑)", "Mode balance, 1 = even (↑)", "Sliced Wasserstein to data (↓)"]
cols = [0, 2, 3]; refs = [ref[0], ref[2], ref[3]]
fig, axs = plt.subplots(1, 3, figsize=(14, 3.6))
for ax, col, title, rf in zip(axs, cols, titles, refs):
    for name, rows in results.items():
        rows = np.array(rows)
        ax.errorbar(STEPS, rows[:, col], yerr=rows[:, 4 + col], marker="o", capsize=2, label=name)
    ax.axhline(rf, ls="--", c="gray", label="real data")
    ax.set_xscale("log"); ax.set_xlabel("sampling steps"); ax.set_title(title, fontsize=9)
axs[2].set_yscale("log"); axs[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig("results/metrics_vs_steps.png", dpi=150); plt.show()


fig, axs = plt.subplots(1, 4, figsize=(12, 3))
for ax, s in zip(axs, [5, 10, 50, 1000]):
    x = ddim_sample(model, sched, 1500, s, eta=0.0, seed=0)
    ax.scatter(x[:, 0], x[:, 1], s=2, alpha=0.5, c=np.arctan2(x[:, 1], x[:, 0]), cmap="hsv")
    ax.set_title(f"DDIM, {s} steps"); ax.set_xlim(-4, 4); ax.set_ylim(-4, 4); ax.set_aspect("equal")
plt.tight_layout(); plt.savefig("results/ddim_same_noise.png", dpi=150); plt.show()
