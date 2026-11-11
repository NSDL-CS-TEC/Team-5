"""Runs check_infonce (DL_Appendix_J.md) on the InfoNCE used by simclr.py, plus an NT-Xent consistency check."""
import numpy as np, torch
from appendix_j_checks import check_infonce
from simclr import info_nce_from_logits, nt_xent

def loss_np(logits):
    L = torch.as_tensor(np.asarray(logits), dtype=torch.float64)
    return info_nce_from_logits(L, torch.arange(L.shape[0])).item()

print(check_infonce(loss_np))

# NT-Xent must equal a brute-force cross-entropy over the 2B-1 other views
torch.manual_seed(0); B, tau = 8, 0.3
z = torch.randn(2 * B, 16, dtype=torch.float64)
loss, _ = nt_xent(z, tau)
zn = torch.nn.functional.normalize(z, dim=1); s = zn @ zn.t() / tau
ref = np.mean([-(s[i, (i + B) % (2 * B)] - torch.logsumexp(torch.cat([s[i, :i], s[i, i + 1:]]), 0)).item() for i in range(2 * B)])
assert abs(loss.item() - ref) < 1e-10, (loss.item(), ref)
print('NT-Xent vs brute force: OK', round(loss.item(), 6))
