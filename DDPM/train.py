
import torch, numpy as np, matplotlib.pyplot as plt
from diffusion import *

torch.manual_seed(0)
sched = Schedule(T=1000)
data = make_dataset(20000, seed=0)
model = MLPDenoiser().to(DEVICE)
print("parameters:", sum(p.numel() for p in model.parameters()))


fig, axs = plt.subplots(1, 5, figsize=(15, 3))
x0 = data[:3000].to(DEVICE)
for ax, t in zip(axs, [0, 50, 150, 400, 999]):
    xt = sched.q_sample(x0, torch.full((len(x0),), t, device=DEVICE), torch.randn_like(x0)).cpu()
    ax.scatter(xt[:, 0], xt[:, 1], s=2, alpha=0.5)
    ax.set_title(f"t = {t}"); ax.set_xlim(-4, 4); ax.set_ylim(-4, 4); ax.set_aspect("equal")
plt.tight_layout(); plt.savefig("results/forward_process.png", dpi=150); plt.show()


losses = train(model, sched, data, steps=8000)
torch.save(model.state_dict(), "results/model.pt")

plt.figure(figsize=(5, 3))
plt.plot(np.convolve(losses, np.ones(50) / 50, mode="valid"))
plt.xlabel("training step"); plt.ylabel("loss (smoothed)"); plt.yscale("log")
plt.tight_layout(); plt.savefig("results/loss.png", dpi=150); plt.show()
