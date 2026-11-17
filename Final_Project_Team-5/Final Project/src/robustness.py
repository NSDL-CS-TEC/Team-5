"""Robustez a ruido gaussiano blanco en inferencia (funciones)."""
from .pipeline import *

# =======================================================
# ROBUSTEZ A RUIDO GAUSSIANO BLANCO (protocolo de Singh et al. 2024, Sensors 24, 6054)
# =======================================================
# - El ruido se agrega SOLO en inferencia, sobre el conjunto de TEST de cada fold, a EEG, a EMG o a
#   ambas modalidades, usando los modelos ya guardados (no se reentrena nada).
# - Se parametriza por VARIANZA, como en el paper: n ~ N(0, sigma^2). Las señales ya están
#   normalizadas (z-score por trial y canal, varianza 1), así que SNR_dB = -10*log10(sigma^2).
#   Singh et al. usan 0.06, 0.09 y 0.12; se agregan niveles más fuertes para ver la curva completa.
# - Emparejamiento: para un mismo (sujeto, fold, varianza, repetición, modalidad) TODOS los modelos
#   ven exactamente la misma realización de ruido, así que las comparaciones son pareadas.
# - Como los backbones están congelados y son los mismos para todas las lambdas del fold, cada
#   señal ruidosa pasa por el backbone una sola vez; los clasificadores unimodales (fc) y las
#   decision layers de cada lambda se evalúan sobre esos embeddings.
import itertools, zlib
from scipy.stats import wilcoxon
import matplotlib.pyplot as plt

# (Constantes NOISE_*, ROB_DIR y ROB_RAW_CSV: ver config.yaml -> robustness)


def _gen(subject, fold, var, rep, modalidad):
    """Generador determinista: misma semilla -> misma realización de ruido para todos los modelos."""
    key = f'{NOISE_SEED}|{subject}|{fold}|{var:g}|{rep}|{modalidad}'
    return torch.Generator().manual_seed(zlib.crc32(key.encode()))


def _embeddings(bb, X, gen=None, var=0.0, batch=128):
    """Embeddings del backbone congelado; si var > 0 agrega ruido N(0, var) a la señal antes."""
    out = []
    with torch.no_grad():
        for i in range(0, X.size(0), batch):
            xb = X[i:i + batch]
            if var > 0:
                xb = xb + torch.randn(xb.shape, generator=gen) * float(np.sqrt(var))
            out.append(bb(xb.to(device)).cpu())
    return torch.cat(out)


def _backbone(state, cfg):
    bb = EEGNetBackbone(tuple(cfg['emb_pool'])).to(device)
    bb.load_state_dict(state)
    return bb.eval()


def _cabezas(ck, fold):
    """Devuelve {nombre_modelo: (tipo, módulo)} con las cabezas entrenadas del fold."""
    cfg = ck['config']
    f = ck['folds'][str(fold)]
    emb = get_embedding_size(tuple(cfg['emb_pool']))
    heads = {}
    for mod in ('eeg', 'emg'):
        fc = nn.Linear(emb, 1)
        fc.load_state_dict({'weight': f['unimodal'][f'{mod}_state']['fc.weight'],
                            'bias': f['unimodal'][f'{mod}_state']['fc.bias']})
        heads[f'{mod.upper()} unimodal'] = (mod, fc.to(device).eval())
    for lk in sorted(f['fusion'], key=float):
        dec = nn.Sequential(nn.Linear(2 * emb, cfg['hidden_units']), nn.ReLU(),
                            nn.Linear(cfg['hidden_units'], 1))
        sd = f['fusion'][lk]['state_dict']
        dec.load_state_dict({k[len('decision.'):]: v for k, v in sd.items() if k.startswith('decision.')})
        heads[f'Fusión λ={lk}'] = ('fusion', dec.to(device).eval())
    return heads


def _probs(tipo, head, e_eeg, e_emg):
    with torch.no_grad():
        if tipo == 'eeg':
            z = head(e_eeg.to(device))
        elif tipo == 'emg':
            z = head(e_emg.to(device))
        else:
            z = head(torch.cat([e_eeg, e_emg], dim=1).to(device))
    return torch.sigmoid(z).cpu().numpy().flatten()


def robustez_sujeto(subject):
    ck = cargar_checkpoint(ruta_checkpoint(subject))
    _verificar_arquitectura(ck)
    cfg = ck['config']
    if not cfg.get('freeze_backbones', True):
        raise ValueError('Esta celda asume backbones congelados (FREEZE_BACKBONES=True).')
    X_eeg, X_emg, y, _ = cargar_datos_cache(subject)
    filas = []
    for fold in sorted(ck['folds'], key=int):
        f = ck['folds'][fold]
        if 'unimodal' not in f or not f['fusion']:
            continue
        fold = int(fold)
        Xe, Xm, yy = _tensores(X_eeg, X_emg, y, f['split']['test'])
        y_np = yy.numpy()
        bb_eeg = _backbone(extraer_backbone(f['unimodal']['eeg_state']), cfg)
        bb_emg = _backbone(extraer_backbone(f['unimodal']['emg_state']), cfg)
        heads = _cabezas(ck, fold)
        e_eeg0, e_emg0 = _embeddings(bb_eeg, Xe), _embeddings(bb_emg, Xm)

        for var in NOISE_VARS:
            reps = range(1) if var == 0 else range(NOISE_REPS)
            for rep in reps:
                if var > 0:
                    e_eeg_n = _embeddings(bb_eeg, Xe, _gen(subject, fold, var, rep, 'eeg'), var)
                    e_emg_n = _embeddings(bb_emg, Xm, _gen(subject, fold, var, rep, 'emg'), var)
                else:
                    e_eeg_n, e_emg_n = e_eeg0, e_emg0
                for target in NOISE_TARGETS:
                    e_eeg = e_eeg_n if target in ('eeg', 'both') else e_eeg0
                    e_emg = e_emg_n if target in ('emg', 'both') else e_emg0
                    for nombre, (tipo, head) in heads.items():
                        met = metricas_binarias(y_np, _probs(tipo, head, e_eeg, e_emg))
                        filas.append({'subject': subject, 'fold': fold, 'target': target,
                                      'noise_var': var,
                                      'snr_db': np.inf if var == 0 else -10 * np.log10(var),
                                      'rep': rep, 'modelo': nombre, **met})
    return filas

__all__ = [n for n in dir() if not n.startswith('__')]
