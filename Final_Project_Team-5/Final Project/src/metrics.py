"""Evaluación: métricas binarias, evaluación de la fusión y Modality Utilization (MU)."""
from .models import *

# =======================================================
# FUNCIONES DE EVALUACIÓN
# =======================================================
def evaluate_fusion(model, X_eeg, X_emg, y):
    """Evaluación estándar del modelo de fusión. Retorna métricas de clasificación."""
    model.eval()
    X_eeg, X_emg, y = X_eeg.to(device), X_emg.to(device), y.to(device)
    with torch.no_grad():
        probs = torch.sigmoid(model(X_eeg, X_emg)).cpu().numpy().flatten()
    preds = (probs > 0.5).astype(int)
    y_np  = y.cpu().numpy()

    report = classification_report(
        y_np, preds,
        labels=[0, 1],
        target_names=['Reposo', 'Movimiento'],
        output_dict=True,
        zero_division=0
    )
    return {
        'acc':            accuracy_score(y_np, preds),
        'auc':            roc_auc_score(y_np, probs),
        'f1':             f1_score(y_np, preds, zero_division=0),
        'precision':      precision_score(y_np, preds, zero_division=0),   # clase positiva = movimiento
        'kappa':          cohen_kappa_score(y_np, preds),
        'recall_reposo':  report['Reposo']['recall'],
        'recall_movim':   report['Movimiento']['recall'],
        'prec_reposo':    report['Reposo']['precision'],
        'prec_movim':     report['Movimiento']['precision'],
        'f1_reposo':      report['Reposo']['f1-score'],
        'f1_movim':       report['Movimiento']['f1-score'],
    }


def compute_fusion_loss(model, X_eeg, X_emg, y):
    """Calcula la BCEWithLogitsLoss del modelo de fusión sobre un conjunto de datos."""
    criterion = nn.BCEWithLogitsLoss()
    model.eval()
    X_eeg, X_emg, y = X_eeg.to(device), X_emg.to(device), y.to(device)
    with torch.no_grad():
        logits = model(X_eeg, X_emg)
        loss   = criterion(logits, y.float().unsqueeze(1))
    return loss.item()


def compute_MU(model, X_eeg, X_emg, y, n_shuffles=10, seed=0):
    """
    Calcula Modality Utilization (MU) según el Algorithm 1 del paper:
      - Compute loss L con el modelo completo.
      - Para cada modalidad M_i: barajar aleatoriamente sus muestras (manteniendo
        las demás intactas) y calcular L_i.
      - MU_i = |L - L_i| / sum_j |L - L_j|
    Se promedia sobre n_shuffles permutaciones para mayor estabilidad.
    """
    rng = np.random.RandomState(seed)

    L = compute_fusion_loss(model, X_eeg, X_emg, y)

    diffs = {'eeg': [], 'emg': []}

    for _ in range(n_shuffles):
        idx_shuf = rng.permutation(len(X_eeg))
        L_eeg = compute_fusion_loss(model, X_eeg[idx_shuf], X_emg, y)
        diffs['eeg'].append(abs(L - L_eeg))

        idx_shuf = rng.permutation(len(X_emg))
        L_emg = compute_fusion_loss(model, X_eeg, X_emg[idx_shuf], y)
        diffs['emg'].append(abs(L - L_emg))

    diff_eeg = np.mean(diffs['eeg'])
    diff_emg = np.mean(diffs['emg'])
    total    = diff_eeg + diff_emg + 1e-8

    return diff_eeg / total, diff_emg / total, L

__all__ = [n for n in dir() if not n.startswith('__')]
