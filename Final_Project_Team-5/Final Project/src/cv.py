"""5-fold estratificado agrupado por trial, firmas y utilidades de guardado."""
from .data import *

# =======================================================
# 5-FOLD ESTRATIFICADO (AGRUPADO POR TRIAL) + UTILIDADES DE GUARDADO
# =======================================================
def crear_splits_mccv(y, groups, n_splits=None, seed=None, test_frac=None, val_frac=None):
    """Monte Carlo CV (repeated random subsampling): n_splits repartos train/val/test independientes
    (por defecto 70/15/15), UNO POR SEMILLA (seed + k). El reparto es por trial (`groups`), así que
    la ventana de reposo y la de movimiento de un mismo trial nunca quedan en conjuntos distintos
    (y, como cada trial aporta una ventana de cada clase, las clases quedan balanceadas).
    Una muestra puede estar en el test de varias repeticiones, de una sola o de ninguna."""
    n_splits  = N_FOLDS if n_splits is None else n_splits
    seed      = CV_SEED if seed is None else seed
    test_frac = MCCV_TEST_FRAC if test_frac is None else test_frac
    val_frac  = MCCV_VAL_FRAC if val_frac is None else val_frac
    y, groups = np.asarray(y), np.asarray(groups)
    ug = np.unique(groups)
    n_te, n_va = int(round(test_frac * len(ug))), int(round(val_frac * len(ug)))
    assert n_te > 0 and n_va > 0 and n_te + n_va < len(ug), 'fracciones de test/val inválidas'
    splits = []
    for k in range(n_splits):
        perm = np.random.RandomState(seed + k).permutation(ug)
        parts = {'test': perm[:n_te], 'val': perm[n_te:n_te + n_va], 'train': perm[n_te + n_va:]}
        sp = {}
        for name in ('train', 'val', 'test'):
            idx = np.where(np.isin(groups, parts[name]))[0]
            assert len(np.unique(y[idx])) == 2, f'split {k}: el conjunto {name} no tiene las dos clases'
            sp[name] = idx.astype(int).tolist()
        assert not (set(sp['train']) & set(sp['val'])) and not (set(sp['train']) & set(sp['test'])) \
            and not (set(sp['val']) & set(sp['test'])), f'split {k}: hay muestras repetidas'
        splits.append(sp)
    return splits


def crear_splits(y, groups, n_folds=None, seed=None, val_splits=None):
    """Devuelve una lista de n_folds dicts {'train','val','test'} con índices (listas de int).
    CV_MODE='kfold':
    - Fold externo: StratifiedGroupKFold -> cada muestra es test exactamente una vez.
    - Split interno (train/val) dentro de los folds restantes, también estratificado y agrupado.
    CV_MODE='mccv': ver crear_splits_mccv (70/15/15 aleatorio por semilla).
    Ningún trial aparece en más de un conjunto."""
    if CV_MODE == 'mccv':
        return crear_splits_mccv(y, groups, n_splits=n_folds, seed=seed)
    if CV_MODE != 'kfold':
        raise ValueError(f"CV_MODE debe ser 'kfold' o 'mccv', no {CV_MODE!r}")
    n_folds    = N_FOLDS if n_folds is None else n_folds
    seed       = CV_SEED if seed is None else seed
    val_splits = VAL_SPLITS if val_splits is None else val_splits
    y, groups = np.asarray(y), np.asarray(groups)
    idx_all = np.arange(len(y))

    outer = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    splits, all_test = [], []
    for k, (trval, test) in enumerate(outer.split(idx_all, y, groups)):
        inner = StratifiedGroupKFold(n_splits=val_splits, shuffle=True, random_state=seed + k)
        tr_rel, va_rel = next(iter(inner.split(trval, y[trval], groups[trval])))
        train, val = trval[tr_rel], trval[va_rel]

        g_tr, g_va, g_te = set(groups[train]), set(groups[val]), set(groups[test])
        assert not (g_tr & g_va) and not (g_tr & g_te) and not (g_va & g_te), \
            f'fold {k}: hay trials repetidos entre train/val/test'
        splits.append({n: np.sort(a).astype(int).tolist()
                       for n, a in (('train', train), ('val', val), ('test', test))})
        all_test.extend(test.tolist())
    assert sorted(all_test) == idx_all.tolist(), 'los folds de test no cubren cada muestra exactamente una vez'
    return splits


def _py(o):
    """Convierte tipos numpy a tipos simples de Python (los tensores pasan tal cual)."""
    if isinstance(o, dict):
        return {(k if isinstance(k, (str, int)) else str(k)): _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def firma(obj):
    """Huella corta de una configuración; decide si lo guardado se puede reutilizar."""
    return hashlib.md5(json.dumps(_py(obj), sort_keys=True, default=str).encode()).hexdigest()[:12]


def hash_datos(X_eeg, X_emg, y, groups):
    h = hashlib.md5()
    for a in (X_eeg, X_emg, y, groups):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:12]


def estado_cpu(state_dict):
    return {k: v.detach().cpu().clone() for k, v in state_dict.items()}


def ruta_checkpoint(subject):
    return os.path.join(OUT_DIR, CHECKPOINT_NAME.format(subject=subject))


def guardar_ckpt(ck, path):
    """Escritura atómica: si se interrumpe a medias, el archivo anterior queda intacto."""
    tmp = path + '.tmp'
    torch.save(_py(ck), tmp)
    os.replace(tmp, path)


def cargar_checkpoint(path):
    return torch.load(path, map_location='cpu', weights_only=True)


# ---------- CSVs derivados del checkpoint (fuente única de verdad) ----------
def resumir(df):
    rows = []
    for (s, lam), d in df.groupby(['subject', 'lambda_L_max'], sort=True):
        nc = d[~d['collapsed'].astype(bool)]
        r = {'subject': s, 'lambda_L_max': lam, 'n_folds': len(d),
             'n_collapsed': int(d['collapsed'].astype(bool).sum()),
             'acc_mean': d['fusion_acc'].mean(), 'acc_std': d['fusion_acc'].std(ddof=1),
             'acc_min': d['fusion_acc'].min(), 'acc_max': d['fusion_acc'].max(),
             'acc_mean_noncollapsed': nc['fusion_acc'].mean() if len(nc) else np.nan,
             'acc_std_noncollapsed': nc['fusion_acc'].std(ddof=1) if len(nc) > 1 else np.nan}
        for c in ['fusion_auc', 'fusion_f1', 'fusion_precision', 'fusion_kappa',
                  'MU_EEG', 'MU_EMG', 'MU_abs_err', 'unimodal_acc_eeg', 'unimodal_acc_emg',
                  *[f'unimodal_{m}_{mod}' for mod in ('eeg', 'emg') for m in ('auc', 'f1', 'precision', 'kappa')]]:
            if c not in d.columns:      # columnas nuevas: pueden faltar en CSVs de corridas antiguas
                continue
            r[f'{c}_mean'] = d[c].mean()
            r[f'{c}_std'] = d[c].std(ddof=1)
        rows.append(r)
    return pd.DataFrame(rows)


def _previo(path, sujetos_actuales):
    """Filas ya guardadas de OTROS sujetos (para no borrarlas al regenerar)."""
    full = os.path.join(OUT_DIR, path)
    if os.path.exists(full):
        d = pd.read_csv(full, dtype={'subject': str})
        return d[~d['subject'].isin(sujetos_actuales)]
    return pd.DataFrame()


def regenerar_csvs(ckpts):
    """Reconstruye los 3 CSVs a partir de los checkpoints en memoria (+ sujetos de corridas anteriores)."""
    rows, hist = [], []
    for subj, ck in ckpts.items():
        for fk, fold in sorted(ck['folds'].items(), key=lambda kv: int(kv[0])):
            for lk, ent in sorted(fold['fusion'].items(), key=lambda kv: float(kv[0])):
                rows.append(ent['metrics'])
                for h in ent['history']:
                    hist.append({'subject': subj, 'fold': int(fk),
                                 'lambda_L_max': ent['lambda_L_max'], **h})
    sujetos = list(ckpts.keys())
    df = pd.concat([_previo(RESULTS_CSV, sujetos), pd.DataFrame(rows)], ignore_index=True)
    dh = pd.concat([_previo(HISTORY_CSV, sujetos), pd.DataFrame(hist)], ignore_index=True)
    if len(df):
        df = df.sort_values(['subject', 'lambda_L_max', 'fold']).reset_index(drop=True)
        df.to_csv(os.path.join(OUT_DIR, RESULTS_CSV), index=False)
        resumir(df).to_csv(os.path.join(OUT_DIR, SUMMARY_CSV), index=False)
    if len(dh):
        dh.to_csv(os.path.join(OUT_DIR, HISTORY_CSV), index=False)
    return df

__all__ = [n for n in dir() if not n.startswith('__')]
