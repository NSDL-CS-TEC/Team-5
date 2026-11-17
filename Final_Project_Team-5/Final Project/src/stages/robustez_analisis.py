# =======================================================
# ANÁLISIS DE ROBUSTEZ: tablas, pruebas pareadas entre sujetos y figura
# =======================================================
# Unidad estadística = SUJETO (n = 43): primero se promedia sobre folds y realizaciones de ruido
# dentro de cada sujeto; luego se compara entre sujetos con Wilcoxon pareado + corrección de Holm.
# Métrica resumen (como la columna "Average Acc." de la Tabla 7 de Singh et al.): accuracy media
# sobre todos los niveles con ruido (varianza > 0).
# (N_BOOT, ALPHA, METRICA y TARGET_NOMBRE: ver config.yaml -> robustness)

df_rob = pd.read_csv(ROB_RAW_CSV, dtype={'subject': str})
modelos = list(dict.fromkeys(df_rob['modelo']))
fusiones = sorted([m for m in modelos if m.startswith('Fusión')], key=lambda m: float(m.split('=')[1]))
ref_fusion = 'Fusión λ=0'
assert ref_fusion in fusiones, 'Falta la fusión con λ=0: agrégala a LAMBDA_LIST y corre el loop principal.'
orden = ['EEG unimodal', 'EMG unimodal'] + fusiones

# ---------- 1) promedio por sujeto ----------
df_subj = (df_rob.groupby(['subject', 'target', 'noise_var', 'modelo'], as_index=False)
                 [['acc', 'auc', 'kappa']].mean())
df_avg = (df_subj[df_subj['noise_var'] > 0]
          .groupby(['subject', 'target', 'modelo'], as_index=False)[['acc', 'auc', 'kappa']].mean())


def boot_ci(x, n_boot=N_BOOT, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    medias = rng.choice(x, (n_boot, len(x)), replace=True).mean(1)
    return np.percentile(medias, [2.5, 97.5])


def holm(p):
    p = np.asarray(p, float)
    orden_p, m = np.argsort(p), len(p)
    ajust, acum = np.empty(m), 0.0
    for r, i in enumerate(orden_p):
        acum = max(acum, min(1.0, (m - r) * p[i]))
        ajust[i] = acum
    return ajust


# ---------- 2) tabla descriptiva: media [IC 95 %] entre sujetos ----------
desc = []
for (target, var, modelo), d in df_subj.groupby(['target', 'noise_var', 'modelo']):
    lo, hi = boot_ci(d[METRICA])
    desc.append({'target': target, 'noise_var': var,
                 'snr_db': np.inf if var == 0 else round(-10 * np.log10(var), 1),
                 'modelo': modelo, 'n_sujetos': len(d), 'media': d[METRICA].mean(),
                 'ic95_lo': lo, 'ic95_hi': hi})
df_desc = pd.DataFrame(desc)
df_desc.to_csv(os.path.join(ROB_DIR, f'robustez_descriptiva_{METRICA}.csv'), index=False)

tabla7 = (df_avg.groupby(['target', 'modelo'])[METRICA]
          .agg(lambda s: f'{100 * s.mean():.1f} [{100 * boot_ci(s)[0]:.1f}, {100 * boot_ci(s)[1]:.1f}]')
          .unstack('target').reindex(orden)[[t for t in NOISE_TARGETS if t in df_avg['target'].unique()]])
limpio = (df_subj[(df_subj['noise_var'] == 0) & (df_subj['target'] == NOISE_TARGETS[0])]
          .groupby('modelo')[METRICA].mean().reindex(orden) * 100).round(1)
tabla7.insert(0, 'limpio', limpio)
tabla7.columns = ['Limpio'] + [f'Prom. {TARGET_NOMBRE[c]}' for c in tabla7.columns[1:]]
tabla7.to_csv(os.path.join(ROB_DIR, f'tabla_robustez_{METRICA}.csv'))
print(f'{METRICA.upper()} (%) media [IC 95 % bootstrap] entre sujetos — promedio sobre niveles con ruido')
print(tabla7.to_string())


# ---------- 3) pruebas pareadas: cada λ>0 vs Fusión λ=0 y vs EMG unimodal ----------
def comparar(df, a, b, keys):
    pa = df[df['modelo'] == a].set_index(keys)[METRICA]
    pb = df[df['modelo'] == b].set_index(keys)[METRICA]
    pa, pb = pa.align(pb, join='inner')
    diff = (pa - pb).values
    if np.allclose(diff, 0):                 # sin diferencias: Wilcoxon no está definido
        stat, p = np.nan, 1.0
    else:
        stat, p = wilcoxon(pa.values, pb.values)
    lo, hi = boot_ci(diff)
    return {'n': len(diff), 'dif_media': diff.mean(), 'dif_ic95_lo': lo, 'dif_ic95_hi': hi,
            'sujetos_gana_A': int((diff > 0).sum()), 'W': stat, 'p': p}


pruebas = []
for target in NOISE_TARGETS:
    for a in [m for m in fusiones if m != ref_fusion]:
        for b in (ref_fusion, 'EMG unimodal'):
            # resumen: promedio sobre niveles con ruido
            pruebas.append({'target': target, 'nivel': 'promedio ruido', 'A': a, 'B': b,
                            **comparar(df_avg[df_avg['target'] == target], a, b, ['subject'])})
            # por nivel (incluye el limpio: ahí se mide el COSTO del balanceo)
            for var in NOISE_VARS:
                d = df_subj[(df_subj['target'] == target) & (df_subj['noise_var'] == var)]
                pruebas.append({'target': target, 'nivel': f'var={var:g}', 'A': a, 'B': b,
                                **comparar(d, a, b, ['subject'])})
df_test = pd.DataFrame(pruebas)
# Holm dentro de cada familia: (resumen) y (por nivel)
df_test['familia'] = np.where(df_test['nivel'] == 'promedio ruido', 'resumen', 'por_nivel')
df_test['p_holm'] = df_test.groupby('familia')['p'].transform(holm)
df_test['signif'] = df_test['p_holm'] < ALPHA
df_test.to_csv(os.path.join(ROB_DIR, f'pruebas_wilcoxon_{METRICA}.csv'), index=False)

print(f'\nWilcoxon pareado entre sujetos (A − B, {METRICA}), promedio sobre niveles con ruido, Holm:')
r = df_test[df_test['familia'] == 'resumen'].copy()
for c in ('dif_media', 'dif_ic95_lo', 'dif_ic95_hi'):
    r[c] = (100 * r[c]).round(2)
print(r[['target', 'A', 'B', 'n', 'dif_media', 'dif_ic95_lo', 'dif_ic95_hi',
         'sujetos_gana_A', 'p', 'p_holm', 'signif']].to_string(index=False))

print('\nCosto en condiciones limpias (var=0):')
r0 = df_test[(df_test['nivel'] == 'var=0') & (df_test['target'] == NOISE_TARGETS[0])].copy()
for c in ('dif_media', 'dif_ic95_lo', 'dif_ic95_hi'):
    r0[c] = (100 * r0[c]).round(2)
print(r0[['A', 'B', 'dif_media', 'dif_ic95_lo', 'dif_ic95_hi', 'p', 'p_holm']].to_string(index=False))

# ---------- 4) figura: accuracy vs varianza del ruido, un panel por modalidad ruidosa ----------
# λ=0 en naranja; λ>0 como rampa ordinal azul (claro -> oscuro = más regularización);
# unimodales en gris con línea discontinua. Cada serie lleva además su propio marcador.
from matplotlib.colors import LinearSegmentedColormap
_lams_pos = [m for m in fusiones if m != ref_fusion]
_rampa = LinearSegmentedColormap.from_list('azul', ['#9ec5f4', '#0d366b'])
azules = [_rampa(t) for t in np.linspace(0, 1, max(len(_lams_pos), 2))]   # una tonalidad por λ>0
estilo = {'EEG unimodal': dict(color='#9a9a94', ls='--', marker='s'),
          'EMG unimodal': dict(color='#4a4a46', ls='--', marker='^'),
          ref_fusion:     dict(color='#eb6834', ls='-', marker='o')}
for i, m in enumerate([m for m in fusiones if m != ref_fusion]):
    estilo[m] = dict(color=azules[min(i, len(azules) - 1)], ls='-', marker='D')

xs = np.arange(len(NOISE_VARS))
etiquetas = ['limpio' if v == 0 else f'{v:g}\n({-10 * np.log10(v) + 0.0:.0f} dB)' for v in NOISE_VARS]
targets_ok = [t for t in NOISE_TARGETS if t in df_desc['target'].unique()]
fig, axes = plt.subplots(1, len(targets_ok), figsize=(5.2 * len(targets_ok), 4.8), sharey=True)
axes = np.atleast_1d(axes)
i_paper = [i for i, v in enumerate(NOISE_VARS) if v in (0.06, 0.09, 0.12)]
for ax, target in zip(axes, targets_ok):
    if i_paper:
        ax.axvspan(min(i_paper) - 0.4, max(i_paper) + 0.4, color='#000000', alpha=0.04, lw=0)
    for m in orden:
        d = df_desc[(df_desc['target'] == target) & (df_desc['modelo'] == m)].set_index('noise_var')
        d = d.reindex(NOISE_VARS)
        st = estilo[m]
        ax.fill_between(xs, 100 * d['ic95_lo'], 100 * d['ic95_hi'], color=st['color'], alpha=0.12, lw=0)
        ax.plot(xs, 100 * d['media'], color=st['color'], ls=st['ls'], marker=st['marker'],
                ms=5, lw=2, label=m)
    ax.set_title(TARGET_NOMBRE[target], fontsize=11)
    ax.set_xticks(xs, etiquetas, fontsize=7.5)
    ax.set_xlabel('Varianza del ruido σ² (SNR)', fontsize=9)
    ax.grid(axis='y', color='#e4e4e0', lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel(f'{"Accuracy" if METRICA == "acc" else METRICA.upper()} en test (%)', fontsize=9)
axes[0].set_ylim(45, 100)
axes[0].axhline(50, color='#bdbdb8', lw=0.8, ls=':')
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=8.5, loc='upper center', ncol=min(len(orden), 5), bbox_to_anchor=(0.5, 1.0))
fig.text(0.01, 0.005, f'Media entre sujetos (n={df_subj["subject"].nunique()}) con IC 95 % bootstrap. '
         'Banda gris: niveles de Singh et al. (2024).', fontsize=7.5, color='#6b6b66')
fig.tight_layout(rect=(0, 0.03, 1, 0.88))
fig_path = os.path.join(ROB_DIR, f'robustez_{METRICA}.png')
fig.savefig(fig_path, dpi=200)
fig.savefig(fig_path.replace('.png', '.pdf'))
plt.show()
print(f'Figura -> {fig_path}')
