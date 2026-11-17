"""Entrenamiento: pre-entrenamiento unimodal y fusión con la pérdida de MU (Singh et al., 2024)."""
from .metrics import *

# =======================================================
# FUNCIONES DE ENTRENAMIENTO
# =======================================================
def loss_factor_warmup(i, lambda_L_max, beta=0.5, delta=0):
    """
    lambda_L(i) = max(0, lambda_L_max * (1 - exp(beta * (delta - i))))
    Eq. 7, Singh et al. 2024.  `i` es la época o el mini-batch según WARMUP_UNIT.
    """
    return max(0.0, lambda_L_max * (1.0 - np.exp(beta * (delta - i))))


def evaluate_fusion_val_loss(model, X_eeg_val, X_emg_val, y_val,
                              lambda_L, mu_targ, focus, criterion,
                              n_shuffles=5, seed=12345):
    model.eval()
    rng = np.random.RandomState(seed)   # mismas permutaciones en cada época
    with torch.no_grad():
        X_eeg_d = X_eeg_val.to(device)
        X_emg_d = X_emg_val.to(device)
        y_d     = y_val.to(device).float().unsqueeze(1)
        n       = X_eeg_d.size(0)

        logits = model(X_eeg_d, X_emg_d)
        L_task = criterion(logits, y_d)
        acc    = ((torch.sigmoid(logits) > 0.5).float() == y_d).float().mean().item()

        L_eeg_sh = 0.0
        L_emg_sh = 0.0
        for _ in range(n_shuffles):
            idx_eeg  = torch.tensor(rng.permutation(n), device=device)
            idx_emg  = torch.tensor(rng.permutation(n), device=device)
            L_eeg_sh = L_eeg_sh + criterion(model(X_eeg_d[idx_eeg], X_emg_d), y_d)
            L_emg_sh = L_emg_sh + criterion(model(X_eeg_d, X_emg_d[idx_emg]), y_d)
        L_eeg_sh = L_eeg_sh / n_shuffles
        L_emg_sh = L_emg_sh / n_shuffles

        diff_eeg = torch.abs(L_task - L_eeg_sh)
        diff_emg = torch.abs(L_task - L_emg_sh)
        total    = diff_eeg + diff_emg + 1e-8
        MU_focus = (diff_eeg / total) if focus == 'eeg' else (diff_emg / total)
        L_mu     = (MU_focus - mu_targ) ** 2
        L_total  = L_task + lambda_L * L_mu

    return L_total.item(), acc, MU_focus.item()


def train_fusion_mu(model, train_loader, lambda_L_max, mu_targ=0.5,
                    focus='eeg', num_epochs=250, seed=0,
                    beta=0.5, delta=0, warmup_unit='epoch',
                    X_eeg_val=None, X_emg_val=None, y_val=None,
                    patience=PATIENCE, verbose=False, tag=''):
    """Algorithm 2. Devuelve (model, info) con info = historial por época, mejor época, épocas corridas."""
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)
    rng = np.random.RandomState(seed)

    use_val, best_loss, best_state, no_improve = X_eeg_val is not None, float('inf'), None, 0
    global_step, best_epoch, epochs_run, history = 0, -1, 0, []

    for epoch in range(num_epochs):
        model.train()
        sums, n_batches, lambda_L_now = np.zeros(3), 0, 0.0
        for batch in train_loader:
            X_eeg_b, X_emg_b, y_b = batch[0].to(device), batch[1].to(device), batch[2].to(device)
            y_b = y_b.float().unsqueeze(1)
            n_b = X_eeg_b.size(0)

            i_warm = epoch if warmup_unit == 'epoch' else global_step
            lambda_L_now = loss_factor_warmup(i_warm, lambda_L_max, beta, delta)

            optimizer.zero_grad()

            # --- L_task: forward pass normal (Eq. 1) ---
            logits = model(X_eeg_b, X_emg_b)
            L_task = criterion(logits, y_b)

            # --- L_i: forward pass con la modalidad shuffled (Eq. 2, Algorithm 2) ---
            idx_eeg = torch.tensor(rng.permutation(n_b), device=device)
            idx_emg = torch.tensor(rng.permutation(n_b), device=device)

            L_eeg_sh = criterion(model(X_eeg_b[idx_eeg], X_emg_b), y_b)
            L_emg_sh = criterion(model(X_eeg_b, X_emg_b[idx_emg]), y_b)

            diff_eeg = torch.abs(L_task - L_eeg_sh)
            diff_emg = torch.abs(L_task - L_emg_sh)
            total    = diff_eeg + diff_emg + 1e-8

            # --- MU_focus y L_mu (Eq. 4 y 6) ---
            MU_focus = (diff_eeg / total) if focus == 'eeg' else (diff_emg / total)
            L_mu     = (MU_focus - mu_targ) ** 2

            # --- L_total y backprop (Eq. 6, Algorithm 2) ---
            L_total = L_task + lambda_L_now * L_mu
            L_total.backward()
            optimizer.step()

            sums += [L_task.item(), L_mu.item(), MU_focus.item()]
            n_batches += 1
            global_step += 1
        epochs_run = epoch + 1

        # --- Fin de época: selección de mejor modelo + early stopping ---
        if use_val:
            # lambda_L(i) usado en el entrenamiento de esta época; el CRITERIO de
            # validación usa lambda_L_max fijo
            val_loss, val_acc, val_mu = evaluate_fusion_val_loss(
                model, X_eeg_val, X_emg_val, y_val,
                lambda_L=lambda_L_max, mu_targ=mu_targ, focus=focus,
                criterion=criterion
            )
            improved = val_loss < best_loss
            history.append({
                'epoch': epoch, 'lambda_L_i': float(lambda_L_now),
                'train_L_task': float(sums[0] / n_batches), 'train_L_mu': float(sums[1] / n_batches),
                'train_MU_focus': float(sums[2] / n_batches),
                'val_loss': float(val_loss), 'val_acc': float(val_acc),
                'val_MU_focus': float(val_mu), 'improved': bool(improved),
            })

            if verbose:
                marca = '*' if improved else ' '
                print(
                    f'      [{tag} λ_max={lambda_L_max}] '
                    f'epoch {epoch:03d} | λ_L(i)={lambda_L_now:8.4f} | '
                    f'val_loss={val_loss:.4f} val_acc={val_acc:.4f} '
                    f'(sin mejora: {no_improve}/{patience}) {marca}'
                    f'MU_focus(val)={val_mu:.3f}'
                )

            if improved:
                best_loss  = val_loss
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    if verbose:
                        print(f'      [{tag} λ_max={lambda_L_max}] early stopping en epoch {epoch:03d}')
                    break  # Early stopping

    if use_val and best_state is not None:
        model.load_state_dict(best_state)

    return model, {'history': history, 'best_epoch': int(best_epoch), 'epochs_run': int(epochs_run)}


def train_unimodal(model, train_loader, num_epochs=250, lr=LR,
                    X_val=None, y_val=None, patience=PATIENCE):
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    use_val   = X_val is not None
    best_acc  = -1.0
    best_state = None
    no_improve = 0

    for epoch in range(num_epochs):
        model.train()
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X_b), y_b.float().unsqueeze(1))
            loss.backward()
            optimizer.step()

        if use_val:
            model.eval()
            with torch.no_grad():
                X_val_d = X_val.to(device)
                y_val_d = y_val.to(device).float().unsqueeze(1)
                preds   = (torch.sigmoid(model(X_val_d)) > 0.5).float()
                val_acc = (preds == y_val_d).float().mean().item()

            if val_acc > best_acc:
                best_acc, best_state, no_improve = val_acc, copy.deepcopy(model.state_dict()), 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

    if use_val and best_state is not None:
        model.load_state_dict(best_state)
    return model


def acc_unimodal(model, X, y):
    model.eval()
    with torch.no_grad():
        preds = (torch.sigmoid(model(X.to(device))) > 0.5).long().cpu().squeeze(1)
    return float((preds == y.cpu()).float().mean().item())


def pretrain_unimodal(X_eeg_train_t, X_emg_train_t, y_train_t,
                      X_eeg_val_t, X_emg_val_t, y_val_t,
                      seed, num_epochs=PRETRAIN_EPOCHS, batch_size=BATCH_SIZE,
                      patience=PATIENCE):
    """Pre-entrena un clasificador por modalidad. Devuelve los dos UnimodalClassifier completos."""
    eeg_loader = DataLoader(TensorDataset(X_eeg_train_t, y_train_t),
                             batch_size=batch_size, shuffle=True,
                             generator=torch.Generator().manual_seed(seed))
    emg_loader = DataLoader(TensorDataset(X_emg_train_t, y_train_t),
                             batch_size=batch_size, shuffle=True,
                             generator=torch.Generator().manual_seed(seed + 1))

    torch.manual_seed(seed)
    model_eeg = UnimodalClassifier().to(device)
    model_eeg = train_unimodal(model_eeg, eeg_loader, num_epochs=num_epochs,
                                X_val=X_eeg_val_t, y_val=y_val_t, patience=patience)

    torch.manual_seed(seed + 1)
    model_emg = UnimodalClassifier().to(device)
    model_emg = train_unimodal(model_emg, emg_loader, num_epochs=num_epochs,
                                X_val=X_emg_val_t, y_val=y_val_t, patience=patience)

    return model_eeg, model_emg

__all__ = [n for n in dir() if not n.startswith('__')]
