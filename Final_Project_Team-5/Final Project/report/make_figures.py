"""Figuras del reporte (en inglés, al ancho de texto LNCS) a partir de los CSV de ../results.

Uso (desde la carpeta report/):  python make_figures.py
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results', 'robustez_ruido')
OUT = os.path.join(HERE, 'figures')
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7.5, 'axes.labelsize': 7, 'legend.fontsize': 6.5,
                     'xtick.labelsize': 6, 'ytick.labelsize': 6.5, 'font.family': 'serif',
                     'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
W = 4.8  # ancho de texto LNCS en pulgadas (12.2 cm)

NAME = {'EEG unimodal': 'EEG only', 'EMG unimodal': 'EMG only'}
STYLE = {'EEG unimodal': dict(color='#9a9a94', ls='--', marker='s'),
         'EMG unimodal': dict(color='#4a4a46', ls='--', marker='^'),
         'Fusión λ=0': dict(color='#eb6834', ls='-', marker='o'),
         'Fusión λ=1': dict(color='#6da7ec', ls='-', marker='D'),
         'Fusión λ=20': dict(color='#2a6bbf', ls='-', marker='D'),
         'Fusión λ=100': dict(color='#0d366b', ls='-', marker='D')}


def nombre(m):
    return NAME.get(m, m.replace('Fusión λ=', 'Fusion λ='))


def boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, float)
    m = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return np.percentile(m, [2.5, 97.5])


def estilo_ejes(ax):
    ax.grid(axis='y', color='#e4e4e0', lw=0.6)
    ax.set_axisbelow(True)


# ---------- Fig. 2: robustez a ruido blanco ----------
d = pd.read_csv(os.path.join(RES, 'robustez_descriptiva_acc.csv'))
vars_ = sorted(d['noise_var'].unique())
xs = np.arange(len(vars_))
lab = ['clean' if v == 0 else f'{-10 * np.log10(v) + 0.0:.0f}' for v in vars_]
modelos = ['EEG unimodal', 'EMG unimodal', 'Fusión λ=0', 'Fusión λ=1', 'Fusión λ=20', 'Fusión λ=100']
fig, axes = plt.subplots(1, 3, figsize=(W, 1.9), sharey=True)
for ax, (t, tit) in zip(axes, [('emg', 'Noise on EMG'), ('eeg', 'Noise on EEG'), ('both', 'Noise on both')]):
    ax.axvspan(0.6, 3.4, color='k', alpha=0.05, lw=0)
    for m in modelos:
        q = d[(d.target == t) & (d.modelo == m)].set_index('noise_var').reindex(vars_)
        st = STYLE[m]
        ax.fill_between(xs, q.ic95_lo, q.ic95_hi, color=st['color'], alpha=0.13, lw=0)
        ax.plot(xs, q.media, color=st['color'], ls=st['ls'], marker=st['marker'], ms=2.6, lw=1.1,
                label=nombre(m))
    ax.set_title(tit)
    ax.set_xticks(xs, lab, rotation=45)
    estilo_ejes(ax)
axes[0].set_ylabel('Test accuracy')
axes[1].set_xlabel('SNR of the corrupted signal (dB)')
axes[0].set_ylim(0.45, 1.0)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, ncol=3, loc='upper center', frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=2.2)
fig.tight_layout(rect=(0, 0, 1, 0.81), w_pad=0.6)
fig.savefig(os.path.join(OUT, 'fig_robustness.pdf'))
plt.close(fig)

# ---------- Fig. 3: compromiso en lambda ----------
c = pd.read_csv(os.path.join(RES, 'compromiso_resumen_acc.csv')).set_index('modelo')
fus = sorted([m for m in c.index if m.startswith('Fusión')], key=lambda m: float(m.split('=')[1]))
f = c.loc[fus]
xl = np.arange(len(fus))
esc = [('limpio', 'Clean', '#2a78d6', 'o'), ('emg', 'EMG noise', '#eb6834', 's'),
       ('eeg', 'EEG noise', '#1baf7a', '^'), ('both', 'Both noisy', '#eda100', 'D')]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 1.95), gridspec_kw={'width_ratios': [1.8, 1]})
for k, nm, col, mk in esc:
    a1.fill_between(xl, f[f'{k}_lo'], f[f'{k}_hi'], color=col, alpha=0.13, lw=0)
    a1.plot(xl, f[k], color=col, marker=mk, ms=2.8, lw=1.1, label=nm)
a1.plot(xl, f['peor_caso'], color='#3a3a38', ls='--', lw=1, label='Worst single-signal failure')
emg_worst = c.loc['EMG unimodal', 'peor_caso']
a1.axhline(emg_worst, color='#4a4a46', ls=':', lw=0.9, label='EMG only, worst failure')
a1.set_xticks(xl, [m.split('=')[1] for m in fus])
a1.set_xlabel('$\\lambda_{\\max}$')
a1.set_ylabel('Test accuracy')
h1, l1 = a1.get_legend_handles_labels()
estilo_ejes(a1)
ps = pd.read_csv(os.path.join(RES, 'compromiso_por_sujeto_acc.csv'))
ci = [boot_ci(ps[ps.modelo == m]['MU_EEG'].dropna()) for m in fus]
a2.fill_between(xl, [x[0] for x in ci], [x[1] for x in ci], color='#2a78d6', alpha=0.15, lw=0)
a2.plot(xl, f['MU_EEG'], color='#2a78d6', marker='o', ms=2.8, lw=1.1)
a2.axhline(0.5, color='#9a9a94', ls='--', lw=0.8)
a2.text(0, 0.515, '$MU_{targ}$', fontsize=6, color='#6b6b66')
a2.set_ylim(0, 0.6)
a2.set_xticks(xl, [m.split('=')[1] for m in fus], fontsize=5.5)
a2.set_xlabel('$\\lambda_{\\max}$')
a2.set_ylabel('$MU_{EEG}$ (clean)')
estilo_ejes(a2)
fig.legend(h1, l1, ncol=3, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 1.0), handlelength=1.8)
fig.tight_layout(rect=(0, 0, 1, 0.80), w_pad=1.0)
fig.savefig(os.path.join(OUT, 'fig_tradeoff.pdf'))
plt.close(fig)

# ---------- Fig. 4: ruido por bandas (sigma^2 = 0.12) ----------
b = pd.read_csv(os.path.join(RES, 'bandas_caida_por_sujeto_acc.csv'))
bandas = ['blanco', 'filtrado', '3–8', '8–13', '13–30', '30–60', '60–120', '120–256']
blab = ['white', 'in-band', '3–8', '8–13', '13–30', '30–60', '60–120', '120–256']
propia = {'eeg': (2, 4), 'emg': (5, 7)}       # índices de bandas angostas dentro del pasa-banda
xb = np.arange(len(bandas))
fig, axes = plt.subplots(1, 2, figsize=(W, 1.9), sharey=True)
for ax, (t, tit, uni) in zip(axes, [('eeg', 'Noise on EEG ($\\sigma^2$=0.12)', 'EEG unimodal'),
                                    ('emg', 'Noise on EMG ($\\sigma^2$=0.12)', 'EMG unimodal')]):
    lo, hi = propia[t]
    ax.axvspan(lo - 0.4, hi + 0.4, color='#2a78d6', alpha=0.07, lw=0)
    ax.axvline(1.5, color='#d0d0cc', lw=0.6)
    for m in [uni, 'Fusión λ=0', 'Fusión λ=1']:
        q = b[(b.target == t) & (b.noise_var == 0.12) & (b.modelo == m)].groupby('banda')['caida']
        mu = q.mean().reindex(bandas)
        ci = q.apply(lambda s: boot_ci(s)).reindex(bandas)
        st = STYLE[m]
        ax.fill_between(xb, [x[0] for x in ci], [x[1] for x in ci], color=st['color'], alpha=0.13, lw=0)
        ax.plot(xb, mu, color=st['color'], ls=st['ls'], marker=st['marker'], ms=2.6, lw=1.1, label=nombre(m))
    ax.axhline(0, color='#bdbdb8', lw=0.6)
    ax.set_title(tit)
    ax.set_xticks(xb, blab, rotation=40, ha='right', rotation_mode='anchor')
    ax.set_xlabel('Noise band (Hz)')
    estilo_ejes(ax)
axes[0].set_ylabel('Accuracy drop (points)')
hh, ll = [], []
for ax in axes:
    for h_, l_ in zip(*ax.get_legend_handles_labels()):
        if l_ not in ll:
            hh.append(h_); ll.append(l_)
fig.legend(hh, ll, ncol=4, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 1.0), handlelength=2)
fig.tight_layout(rect=(0, 0, 1, 0.89), w_pad=0.8)
fig.savefig(os.path.join(OUT, 'fig_bands.pdf'))
plt.close(fig)
print('Figuras ->', OUT)
