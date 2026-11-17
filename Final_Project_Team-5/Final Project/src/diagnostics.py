"""Diagnóstico opcional de la fusión (runtime.run_diagnostics)."""
from .embeddings import *

# =======================================================
# DIAGNÓSTICO OPCIONAL (RUN_DIAGNOSTICS = True)
# =======================================================
def diagnostico_fusion(seed_data, seed=0, n_steps=30):
    from sklearn.linear_model import LogisticRegression

    torch.manual_seed(seed)
    model = LateFusionModel(
        pretrained_eeg_backbone=seed_data['backbone_eeg_state'],
        pretrained_emg_backbone=seed_data['backbone_emg_state'],
        freeze_backbones=FREEZE_BACKBONES
    ).to(device)

    # ---------- 1) parámetros entrenables ----------
    print('Entrenables :', [n for n, p in model.named_parameters() if p.requires_grad])
    print('Congelados  :', sum(1 for _, p in model.named_parameters() if not p.requires_grad), 'tensores')

    loader = DataLoader(TensorDataset(seed_data['X_eeg_train_t'],
                                      seed_data['X_emg_train_t'],
                                      seed_data['y_train_t']),
                        batch_size=BATCH_SIZE, shuffle=True)
    Xe_tr, Xm_tr, y_tr = loader.dataset.tensors
    Xe_va, Xm_va, y_va = seed_data['X_eeg_val_t'], seed_data['X_emg_val_t'], seed_data['y_val_t']

    # ---------- 2) calidad de los embeddings congelados ----------
    def embed(backbone, X):
        backbone.eval()
        out = []
        with torch.no_grad():
            for i in range(0, X.size(0), 64):
                out.append(backbone(X[i:i+64].to(device)).cpu())
        return torch.cat(out)

    E = {
        'EEG': (embed(model.backbone_eeg, Xe_tr), embed(model.backbone_eeg, Xe_va)),
        'EMG': (embed(model.backbone_emg, Xm_tr), embed(model.backbone_emg, Xm_va)),
    }
    for name, (tr, va) in E.items():
        print(f'{name}: media|e|={tr.abs().mean():.4g} | std entre muestras (prom. por feature)='
              f'{tr.std(dim=0).mean():.4g} | frac. ceros={(tr == 0).float().mean():.3f} | '
              f'NaN={torch.isnan(tr).any().item()}')

    def logreg_acc(tr, va):
        mu, sd = tr.mean(0), tr.std(0) + 1e-6
        clf = LogisticRegression(max_iter=2000, C=0.1)
        clf.fit(((tr - mu) / sd).numpy(), y_tr.numpy())
        return clf.score(((va - mu) / sd).numpy(), y_va.numpy())

    both_tr = torch.cat([E['EEG'][0], E['EMG'][0]], dim=1)
    both_va = torch.cat([E['EEG'][1], E['EMG'][1]], dim=1)
    print(f'Val acc regresión logística sobre embeddings congelados -> '
          f'EEG: {logreg_acc(*E["EEG"]):.3f} | EMG: {logreg_acc(*E["EMG"]):.3f} | '
          f'EEG+EMG: {logreg_acc(both_tr, both_va):.3f}   (línea base ~0.50)')

    # ---------- 3) ¿las decision layers reciben gradiente y cambian? ----------
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)
    dl0 = [p.detach().clone() for p in model.decision.parameters()]

    def val_loss():
        model.eval()
        with torch.no_grad():
            return criterion(model(Xe_va.to(device), Xm_va.to(device)),
                             y_va.to(device).float().unsqueeze(1)).item()

    print(f'val_loss antes de entrenar: {val_loss():.4f}')
    step = 0
    model.train()
    while step < n_steps:
        for batch in loader:
            optimizer.zero_grad()
            logits = model(batch[0].to(device), batch[1].to(device))
            loss = criterion(logits, batch[2].to(device).float().unsqueeze(1))
            loss.backward()
            if step == 0:
                g = model.decision[0].weight.grad
                print(f'paso 0: loss={loss.item():.4f} | decision[0].weight.grad es None? {g is None} | '
                      f'||grad||={(g.norm().item() if g is not None else float("nan")):.4g}')
            optimizer.step()
            step += 1
            if step >= n_steps:
                break
    model.eval()
    d_dl = sum(((p - p0) ** 2).sum() for p, p0 in zip(model.decision.parameters(), dl0)).sqrt()
    print(f'tras {n_steps} pasos: ||Δdecision||={d_dl.item():.4g} | val_loss={val_loss():.4f}')

__all__ = [n for n in dir() if not n.startswith('__')]
