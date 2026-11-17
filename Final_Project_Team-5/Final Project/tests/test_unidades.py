"""Pruebas unitarias de las piezas que sostienen las conclusiones."""
import numpy as np
import torch

from src import bands as B


def test_warmup_de_lambda():
    """λ(i) arranca en 0, crece de forma monótona hacia λ_max y es 0 si λ_max = 0 (baseline)."""
    vals = [B.loss_factor_warmup(i, 10.0, beta=0.5, delta=0) for i in range(30)]
    assert vals[0] == 0.0
    assert all(b >= a for a, b in zip(vals, vals[1:]))
    assert abs(vals[-1] - 10.0) < 1e-4
    assert all(B.loss_factor_warmup(i, 0.0) == 0.0 for i in range(10))


def test_splits_sin_fuga_entre_trials():
    """Cada ventana es test exactamente una vez y ningún trial cruza entre train/val/test."""
    y = np.array([0] * 40 + [1] * 40)
    groups = np.concatenate([np.arange(40)] * 2)
    splits = B.crear_splits(y, groups, n_folds=5, seed=0, val_splits=5)
    test_total = np.sort(np.concatenate([s['test'] for s in splits]))
    assert np.array_equal(test_total, np.arange(80))
    for s in splits:
        g = {k: set(groups[s[k]]) for k in ('train', 'val', 'test')}
        assert not (g['train'] & g['val']) and not (g['train'] & g['test']) and not (g['val'] & g['test'])
        assert all(len(np.unique(y[s[k]])) == 2 for k in ('train', 'val', 'test'))


def test_modality_utilization_es_una_proporcion():
    """MU_EEG y MU_EMG están en [0, 1] y suman 1 (salvo el término de estabilidad 1e-8 del
    denominador, que solo se nota con un modelo sin entrenar, cuyas diferencias de pérdida son ~1e-5)."""
    torch.manual_seed(0)
    model = B.LateFusionModel(freeze_backbones=True, hidden_units=B.HIDDEN_UNITS,
                              emb_pool=B.EMB_POOL).to(B.device).eval()
    X = torch.randn(16, 1, 8, 1024)
    y = torch.tensor([0, 1] * 8)
    mu_eeg, mu_emg, _ = B.compute_MU(model, X, torch.randn(16, 1, 8, 1024), y, n_shuffles=3, seed=0)
    assert 0 <= mu_eeg <= 1 and 0 <= mu_emg <= 1
    assert abs(mu_eeg + mu_emg - 1) < 1e-3


def test_ruido_por_banda_potencia_y_espectro():
    """Cada condición de ruido tiene varianza exacta σ² y toda su energía dentro de la banda."""
    f = torch.fft.rfftfreq(1024, d=1.0 / B.FS_RUIDO)
    for nombre, banda in B.BANDAS_RUIDO.items():
        for mod in ('eeg', 'emg'):
            n = B._ruido_banda((32, 1, 8, 1024), torch.Generator().manual_seed(1), 0.5, banda, mod)
            assert torch.allclose(n.var(dim=-1), torch.full_like(n.var(dim=-1), 0.5), atol=1e-4), nombre
            b = B.BANDA_PROPIA[mod] if banda == 'propia' else banda
            if b is not None:
                P = (torch.fft.rfft(n, dim=-1).abs() ** 2).sum((0, 1, 2))
                frac = P[(f >= b[0]) & (f <= b[1])].sum() / P.sum()
                assert frac > 0.999, (nombre, mod, float(frac))


def test_ruido_determinista_y_pareado():
    """La misma clave da la misma realización (todos los modelos ven el mismo ruido)."""
    a = torch.randn(5, generator=B._gen('001', 0, 0.12, 0, 'eeg'))
    b = torch.randn(5, generator=B._gen('001', 0, 0.12, 0, 'eeg'))
    c = torch.randn(5, generator=B._gen('001', 0, 0.12, 1, 'eeg'))
    assert torch.equal(a, b) and not torch.equal(a, c)
