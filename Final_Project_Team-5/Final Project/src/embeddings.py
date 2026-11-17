"""Embeddings congelados (caché) y reportes por fold."""
from .cv import *

# =======================================================
# EMBEDDINGS CONGELADOS (CACHÉ) + REPORTES VERBOSE
# =======================================================
# Con FREEZE_BACKBONES=True los backbones no cambian durante la fusión (modo eval, sin dropout,
# BatchNorm con estadísticas fijas): su salida (el embedding) es una función fija de cada ventana.
# Se calcula UNA vez por fold, se guarda en EMB_DIR/sub-XXX/fold_K/embeddings.npz y la fusión
# (solo las decision layers) se entrena sobre esos embeddings: mismo resultado, mucho más rápido.

class TeeLog:
    """Duplica todo lo que se imprime en un archivo (modo append). Uso: with TeeLog(ruta): ..."""
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.f = open(self.path, 'a', encoding='utf-8')
        self.f.write(f'\n##### {time.strftime("%Y-%m-%d %H:%M:%S")} #####\n')
        self.old = sys.stdout
        sys.stdout = self
        return self

    def write(self, s):
        self.old.write(s)
        self.f.write(s)
        return len(s)

    def flush(self):
        self.old.flush()
        self.f.flush()

    def __getattr__(self, name):          # isatty, encoding, ... del stdout original
        return getattr(self.old, name)

    def __exit__(self, *exc):
        sys.stdout = self.old
        self.f.close()


def ruta_fold(subject, k):
    return os.path.join(EMB_DIR, f'sub-{subject}', f'fold_{k}')


class EmbeddingFusionView(nn.Module):
    """Vista de un LateFusionModel (backbones congelados) que recibe EMBEDDINGS en vez de señales.
    Comparte los parámetros de model.decision: entrenar la vista entrena el modelo completo, cuyo
    state_dict (backbones + decision) es el que se guarda en el checkpoint."""
    def __init__(self, model):
        super().__init__()
        self.decision = model.decision

    def forward(self, e_eeg, e_emg):
        return self.decision(torch.cat([e_eeg, e_emg], dim=1))


def calcular_embeddings(bb_state, X, batch=128):
    bb = EEGNetBackbone().to(device)
    bb.load_state_dict(bb_state)
    bb.eval()
    out = []
    with torch.no_grad():
        for i in range(0, X.size(0), batch):
            out.append(bb(X[i:i + batch].to(device)).cpu())
    return torch.cat(out)


def embeddings_fold(subject, k, sig_u, bb_eeg, bb_emg, raw, sp):
    """raw = {'train'|'val'|'test': (X_eeg, X_emg, y)} (tensores). Devuelve lo mismo pero con los
    embeddings en lugar de las señales. Usa EMB_DIR/sub-XXX/fold_K/embeddings.npz si su firma
    (extractores + split + datos) coincide; si no, lo calcula y lo guarda."""
    d = ruta_fold(subject, k)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, 'embeddings.npz')
    if os.path.exists(path):
        try:
            z = np.load(path)
            if str(z['sig']) == sig_u:
                print(f'    Embeddings congelados leídos de {path}')
                return {s: (torch.tensor(z[f'eeg_{s}']), torch.tensor(z[f'emg_{s}']), raw[s][2])
                        for s in ('train', 'val', 'test')}
            print('    [!] Los embeddings guardados son de otros extractores/split; se recalculan.')
        except Exception as e:
            print(f'    [!] No se pudieron leer los embeddings ({e}); se recalculan.')
    emb, arrays = {}, {'sig': sig_u}
    for s in ('train', 'val', 'test'):
        Xe, Xm, yy = raw[s]
        Ee, Em = calcular_embeddings(bb_eeg, Xe), calcular_embeddings(bb_emg, Xm)
        emb[s] = (Ee, Em, yy)
        arrays.update({f'eeg_{s}': Ee.numpy(), f'emg_{s}': Em.numpy(),
                       f'y_{s}': yy.numpy(), f'idx_{s}': np.asarray(sp[s], dtype=int)})
    tmp = os.path.join(d, 'embeddings.tmp.npz')
    np.savez(tmp, **arrays)
    os.replace(tmp, path)
    print(f'    Embeddings congelados guardados en {path} (dim. {emb["train"][0].shape[1]} por modalidad)')
    return emb


# ---------- métricas: Accuracy, AUC, F1, Precision, Cohen's kappa (clase positiva = movimiento) ----------
def metricas_binarias(y_np, probs, umbral=0.5):
    y_np, probs = np.asarray(y_np), np.asarray(probs)
    preds = (probs > umbral).astype(int)
    auc = roc_auc_score(y_np, probs) if len(np.unique(y_np)) > 1 else float('nan')
    return {'acc': float(accuracy_score(y_np, preds)), 'auc': float(auc),
            'f1': float(f1_score(y_np, preds, zero_division=0)),
            'precision': float(precision_score(y_np, preds, zero_division=0)),
            'kappa': float(cohen_kappa_score(y_np, preds))}


def predecir(model, Xe, Xm):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(Xe.to(device), Xm.to(device))).cpu().numpy().flatten()


def metricas_unimodal(uni, Xe_te, Xm_te, y_te):
    """Las 4 métricas nuevas (AUC, F1, Precision, κ) de cada extractor unimodal sobre el test
    (la accuracy unimodal ya se guarda en uni['metrics'])."""
    out = {}
    for mod, X in (('eeg', Xe_te), ('emg', Xm_te)):
        m = UnimodalClassifier().to(device)
        m.load_state_dict(uni[f'{mod}_state'])
        m.eval()
        with torch.no_grad():
            probs = torch.sigmoid(m(X.to(device))).cpu().numpy().flatten()
        met = metricas_binarias(y_te.numpy(), probs)
        for name in ('auc', 'f1', 'precision', 'kappa'):
            out[f'unimodal_{name}_{mod}'] = met[name]
    return out


def red_desde_entrada(ent, bb_eeg, bb_emg, usar_emb):
    """Reconstruye (en eval) la red de fusión guardada en el checkpoint: el modelo completo, o su
    vista sobre embeddings si usar_emb."""
    model = LateFusionModel(pretrained_eeg_backbone=bb_eeg, pretrained_emg_backbone=bb_emg,
                            freeze_backbones=FREEZE_BACKBONES).to(device)
    model.load_state_dict(ent['state_dict'])
    model.eval()
    return EmbeddingFusionView(model) if usar_emb else model


def ruta_reporte(fold_dir, lk):
    return os.path.join(fold_dir, f'fusion_lam{lk}.json')


def escribir_reporte_fusion(fold_dir, lk, ent, net, data_in, sp):
    """Guarda (y muestra) el reporte verbose de una fusión: métricas en train/val/test, matriz de
    confusión, classification_report, historial por época y las predicciones por ventana."""
    rep = {'lambda_L_max': ent['lambda_L_max'], 'metrics_row': ent['metrics'],
           'history': ent['history'], 'splits': {}}
    filas = []
    for s in ('train', 'val', 'test'):
        Xe, Xm, yy = data_in[s]
        probs = predecir(net, Xe, Xm)
        y_np = yy.numpy()
        preds = (probs > 0.5).astype(int)
        met = metricas_binarias(y_np, probs)
        tn, fp, fn, tp = confusion_matrix(y_np, preds, labels=[0, 1]).ravel()
        rep['splits'][s] = {
            **met, 'confusion_matrix': {'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)},
            'classification_report': classification_report(
                y_np, preds, labels=[0, 1], target_names=['Reposo', 'Movimiento'],
                output_dict=True, zero_division=0)}
        filas += [{'split': s, 'idx': int(i), 'y_true': int(t), 'prob_movimiento': float(p), 'pred': int(q)}
                  for i, t, p, q in zip(sp[s], y_np, probs, preds)]
        print(f'      [{s:5}] acc={met["acc"]:.3f} auc={met["auc"]:.3f} f1={met["f1"]:.3f} '
              f'precision={met["precision"]:.3f} kappa={met["kappa"]:.3f} | TN={tn} FP={fp} FN={fn} TP={tp}')
    with open(ruta_reporte(fold_dir, lk), 'w', encoding='utf-8') as f:
        json.dump(_py(rep), f, indent=2, ensure_ascii=False)
    pd.DataFrame(filas).to_csv(os.path.join(fold_dir, f'fusion_lam{lk}_predicciones.csv'), index=False)

__all__ = [n for n in dir() if not n.startswith('__')]
