"""Robustez a ruido de igual potencia restringido a bandas de frecuencia (funciones)."""
from .robustness import *

# =======================================================
# RUIDO POR BANDAS DE FRECUENCIA (EEG vs EMG)   (correr después de la celda de robustez)
# =======================================================
# Pregunta: ¿el EEG es más sensible al ruido en ciertas bandas (μ/β, donde está la información de
# movimiento) y el EMG, al ser de banda ancha, se ve menos afectado por la banda del ruido?
# Diseño:
#   - MISMA POTENCIA, DISTINTA BANDA: el ruido gaussiano se restringe a una banda con una máscara en
#     frecuencia (FFT) y se re-escala para que su varianza por canal y ventana sea exactamente σ².
#     Así todas las condiciones tienen la misma SNR; solo cambia DÓNDE cae la energía del ruido.
#   - 'blanco' = el experimento anterior (energía repartida en 0–256 Hz).
#   - 'filtrado' = ruido restringido a la banda del preprocesamiento de esa señal (EEG 3–30 Hz,
#     EMG 20–256 Hz): lo que quedaría del ruido en un sistema real tras el mismo filtro.
#   - Solo inferencia, mismos checkpoints, misma realización de ruido para todos los modelos.
# Reutiliza _gen, _backbone, _cabezas, _probs de la celda de robustez.
from scipy.stats import friedmanchisquare

# (Constantes BANDAS_RUIDO, BANDA_*: ver config.yaml -> bands)


def _ruido_banda(shape, gen, var, banda, modalidad):
    """Ruido con varianza σ² por canal y ventana, con toda su energía dentro de `banda`."""
    n = torch.randn(shape, generator=gen)
    if banda == 'propia':
        banda = BANDA_PROPIA[modalidad]
    if banda is not None:
        T = shape[-1]
        f = torch.fft.rfftfreq(T, d=1.0 / FS_RUIDO)
        mask = ((f >= banda[0]) & (f <= banda[1])).float()
        n = torch.fft.irfft(torch.fft.rfft(n, dim=-1) * mask, n=T, dim=-1)
    n = n / n.std(dim=-1, keepdim=True).clamp_min(1e-8)
    return n * float(np.sqrt(var))


def _emb_banda(bb, X, gen, var, banda, modalidad, batch=128):
    out = []
    with torch.no_grad():
        for i in range(0, X.size(0), batch):
            xb = X[i:i + batch]
            xb = xb + _ruido_banda(xb.shape, gen, var, banda, modalidad)
            out.append(bb(xb.to(device)).cpu())
    return torch.cat(out)


def robustez_bandas_sujeto(subject):
    ck = cargar_checkpoint(ruta_checkpoint(subject))
    _verificar_arquitectura(ck)
    cfg = ck['config']
    X_eeg, X_emg, y, _ = cargar_datos_cache(subject)
    filas = []
    for fold in sorted(ck['folds'], key=int):
        f = ck['folds'][fold]
        if 'unimodal' not in f or not f['fusion']:
            continue
        fold = int(fold)
        Xe, Xm, yy = _tensores(X_eeg, X_emg, y, f['split']['test'])
        y_np = yy.numpy()
        bbs = {'eeg': _backbone(extraer_backbone(f['unimodal']['eeg_state']), cfg),
               'emg': _backbone(extraer_backbone(f['unimodal']['emg_state']), cfg)}
        Xs = {'eeg': Xe, 'emg': Xm}
        heads = _cabezas(ck, fold)
        e0 = {m: _embeddings(bbs[m], Xs[m]) for m in ('eeg', 'emg')}
        for nombre, (tipo, head) in heads.items():           # referencia limpia
            met = metricas_binarias(y_np, _probs(tipo, head, e0['eeg'], e0['emg']))
            filas.append({'subject': subject, 'fold': fold, 'target': 'ninguno', 'banda': 'limpio',
                          'noise_var': 0.0, 'rep': 0, 'modelo': nombre, **met})
        for target in BANDA_TARGETS:
            for banda_nom, banda in BANDAS_RUIDO.items():
                for var in BANDA_VARS:
                    for rep in range(BANDA_REPS):
                        gen = _gen(subject, fold, var, rep, f'{target}|{banda_nom}')
                        e = dict(e0)
                        e[target] = _emb_banda(bbs[target], Xs[target], gen, var, banda, target)
                        for nombre, (tipo, head) in heads.items():
                            met = metricas_binarias(y_np, _probs(tipo, head, e['eeg'], e['emg']))
                            filas.append({'subject': subject, 'fold': fold, 'target': target,
                                          'banda': banda_nom, 'noise_var': var, 'rep': rep,
                                          'modelo': nombre, **met})
    return filas

__all__ = [n for n in dir() if not n.startswith('__')]
