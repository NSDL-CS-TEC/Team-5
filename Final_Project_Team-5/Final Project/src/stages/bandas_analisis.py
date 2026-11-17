# =======================================================
# ANÁLISIS DEL RUIDO POR BANDAS
# =======================================================
# Medida: CAÍDA de accuracy (puntos) = limpio − con ruido, por sujeto (promedio sobre folds y reps).
#   1) Tabla de caídas por banda y modelo (media [IC 95 %] entre sujetos).
#   2) ¿Importa la banda? Friedman entre las 6 bandas angostas, por modelo y señal ruidosa, con la
#      W de Kendall (0 = la banda no importa, 1 = todos los sujetos ordenan las bandas igual). Comparar
#      W del EEG unimodal (ruido en EEG) contra W del EMG unimodal (ruido en EMG) responde la pregunta.
#   3) ¿El ruido realista (filtrado con la banda propia) daña menos que el blanco? Wilcoxon + Holm.
# (MODELOS_BANDA: ver config.yaml -> bands.figure_models)
BANDAS_ANGOSTAS = [b for b, v in BANDAS_RUIDO.items() if isinstance(v, tuple)]

df_band = pd.read_csv(BANDA_RAW_CSV, dtype={'subject': str})
mods_b = [m for m in MODELOS_BANDA if m in set(df_band['modelo'])]
limpio_b = (df_band[df_band['banda'] == 'limpio'].groupby(['subject', 'modelo'])[METRICA].mean())
ruid = (df_band[df_band['banda'] != 'limpio']
        .groupby(['subject', 'target', 'banda', 'noise_var', 'modelo'])[METRICA].mean().reset_index())
ruid['caida'] = 100 * (ruid.set_index(['subject', 'modelo']).index.map(limpio_b) - ruid[METRICA])
ruid.to_csv(os.path.join(ROB_DIR, f'bandas_caida_por_sujeto_{METRICA}.csv'), index=False)

# ---------- 1) tabla de caídas ----------
orden_b = list(BANDAS_RUIDO)
for target in BANDA_TARGETS:
    for var in BANDA_VARS:
        d = ruid[(ruid['target'] == target) & (ruid['noise_var'] == var)]
        tab = (d.groupby(['banda', 'modelo'])['caida']
               .agg(lambda s: f'{s.mean():5.1f} [{boot_ci(s)[0]:.1f}, {boot_ci(s)[1]:.1f}]')
               .unstack('modelo').reindex(orden_b)[mods_b])
        print(f'\nCaída de {METRICA} (puntos) — ruido en {target.upper()}, σ²={var:g} '
              f'({-10 * np.log10(var) + 0.0:.0f} dB). Mayor = peor.')
        print(tab.to_string())
        tab.to_csv(os.path.join(ROB_DIR, f'bandas_tabla_{target}_var{var:g}_{METRICA}.csv'))

# ---------- 2) ¿importa la banda?  Friedman + W de Kendall ----------
fr = []
for (target, var, modelo), d in ruid[ruid['banda'].isin(BANDAS_ANGOSTAS)].groupby(['target', 'noise_var', 'modelo']):
    if modelo not in mods_b:
        continue
    piv = d.pivot(index='subject', columns='banda', values='caida')[BANDAS_ANGOSTAS].dropna()
    n, k = piv.shape
    if np.allclose(piv.values, piv.values[:, :1]):           # sin variación entre bandas
        chi2, p = 0.0, 1.0
    else:
        chi2, p = friedmanchisquare(*[piv[c].values for c in BANDAS_ANGOSTAS])
    medias = piv.mean()
    fr.append({'target': target, 'noise_var': var, 'modelo': modelo, 'n': n, 'chi2': chi2, 'p': p,
               'W_kendall': chi2 / (n * (k - 1)),
               'banda_peor': medias.idxmax(), 'caida_peor': medias.max(),
               'banda_menos': medias.idxmin(), 'caida_menos': medias.min(),
               'rango_caida': medias.max() - medias.min()})
df_fr = pd.DataFrame(fr)
df_fr['p_holm'] = holm(df_fr['p'].values)
df_fr.to_csv(os.path.join(ROB_DIR, f'bandas_friedman_{METRICA}.csv'), index=False)
print('\n¿Importa la banda del ruido? Friedman entre bandas angostas (W de Kendall: 0 = no importa, 1 = máximo)')
v = df_fr.copy()
for c in ('caida_peor', 'caida_menos', 'rango_caida', 'chi2'):
    v[c] = v[c].round(1)
v['W_kendall'] = v['W_kendall'].round(3)
print(v[['target', 'noise_var', 'modelo', 'W_kendall', 'banda_peor', 'caida_peor', 'banda_menos',
         'caida_menos', 'rango_caida', 'p_holm']].to_string(index=False))

# comparación directa EEG vs EMG: W y rango de la señal ruidosa en su propio modelo unimodal
print('\nSensibilidad a la banda de cada señal (su propio modelo unimodal):')
for var in BANDA_VARS:
    for target, mod in (('eeg', 'EEG unimodal'), ('emg', 'EMG unimodal')):
        r = df_fr[(df_fr['target'] == target) & (df_fr['noise_var'] == var) & (df_fr['modelo'] == mod)]
        if len(r):
            r = r.iloc[0]
            print(f'  σ²={var:g}  ruido en {target.upper()} -> {mod}: W={r.W_kendall:.2f}, '
                  f'peor banda {r.banda_peor} ({r.caida_peor:.1f} pts), menos dañina {r.banda_menos} '
                  f'({r.caida_menos:.1f} pts)')

# ---------- 3) ruido blanco vs filtrado (realista) ----------
wb = []
for (target, var, modelo), d in ruid[ruid['banda'].isin(['blanco', 'filtrado'])].groupby(['target', 'noise_var', 'modelo']):
    if modelo not in mods_b:
        continue
    piv = d.pivot(index='subject', columns='banda', values='caida').dropna()
    diff = (piv['blanco'] - piv['filtrado']).values
    p = 1.0 if np.allclose(diff, 0) else wilcoxon(piv['blanco'], piv['filtrado']).pvalue
    lo, hi = boot_ci(diff)
    wb.append({'target': target, 'noise_var': var, 'modelo': modelo, 'caida_blanco': piv['blanco'].mean(),
               'caida_filtrado': piv['filtrado'].mean(), 'dif': diff.mean(), 'dif_lo': lo, 'dif_hi': hi, 'p': p})
df_wb = pd.DataFrame(wb)
df_wb['p_holm'] = holm(df_wb['p'].values)
df_wb.to_csv(os.path.join(ROB_DIR, f'bandas_blanco_vs_filtrado_{METRICA}.csv'), index=False)
print('\nRuido blanco vs filtrado con la banda propia (dif > 0: el blanco daña más):')
print(df_wb.round({'caida_blanco': 1, 'caida_filtrado': 1, 'dif': 1, 'dif_lo': 1, 'dif_hi': 1})
      [['target', 'noise_var', 'modelo', 'caida_blanco', 'caida_filtrado', 'dif', 'dif_lo', 'dif_hi', 'p_holm']]
      .to_string(index=False))

# ---------- 4) figura: caída por banda, filas = σ², columnas = señal ruidosa ----------
# Unimodal de la señal ruidosa en gris; λ=0 naranja; λ>0 en azul (claro -> oscuro).
# Sombreado: banda que deja pasar el preprocesamiento de esa señal.
est_b = {'EEG unimodal': dict(color='#7a7a75', ls='--', marker='s'),
         'EMG unimodal': dict(color='#7a7a75', ls='--', marker='^'),
         'Fusión λ=0':   dict(color='#eb6834', ls='-', marker='o')}
_pos = [m for m in mods_b if m.startswith('Fusión') and m != 'Fusión λ=0']
for i, m in enumerate(_pos):
    est_b[m] = dict(color=_rampa(i / max(len(_pos) - 1, 1)), ls='-', marker='D')
xb = np.arange(len(orden_b))
fig, axes = plt.subplots(len(BANDA_VARS), len(BANDA_TARGETS), figsize=(11, 3.6 * len(BANDA_VARS)),
                         sharey='row', squeeze=False)
for r, var in enumerate(BANDA_VARS):
    for c, target in enumerate(BANDA_TARGETS):
        ax = axes[r, c]
        lo_p, hi_p = BANDA_PROPIA[target]
        dentro = [i for i, b in enumerate(orden_b) if isinstance(BANDAS_RUIDO[b], tuple)
                  and BANDAS_RUIDO[b][0] >= lo_p - 1e-9 and BANDAS_RUIDO[b][1] <= hi_p + 1e-9]
        if dentro:
            ax.axvspan(min(dentro) - 0.4, max(dentro) + 0.4, color='#2a78d6', alpha=0.06, lw=0)
        ax.axvline(1.5, color='#d0d0cc', lw=0.8)               # separa blanco/filtrado de las angostas
        uni_ok = 'EEG unimodal' if target == 'eeg' else 'EMG unimodal'
        for m in [x for x in mods_b if x == uni_ok or x.startswith('Fusión')]:
            d = (ruid[(ruid['target'] == target) & (ruid['noise_var'] == var) & (ruid['modelo'] == m)]
                 .groupby('banda')['caida'])
            mu_, ci = d.mean().reindex(orden_b), d.apply(lambda s: boot_ci(s)).reindex(orden_b)
            st = est_b[m]
            ax.fill_between(xb, [x[0] for x in ci], [x[1] for x in ci], color=st['color'], alpha=0.12, lw=0)
            ax.plot(xb, mu_, color=st['color'], ls=st['ls'], marker=st['marker'], ms=5, lw=2, label=m)
        ax.axhline(0, color='#bdbdb8', lw=0.8)
        ax.set_xticks(xb, [b if b in ('blanco', 'filtrado') else f'{b}\nHz' for b in orden_b], fontsize=7.5)
        ax.set_title(f'Ruido en {target.upper()} — σ²={var:g} ({-10 * np.log10(var) + 0.0:.0f} dB)', fontsize=10)
        ax.grid(axis='y', color='#e4e4e0', lw=0.8); ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        if c == 0:
            ax.set_ylabel(f'Caída de {"accuracy" if METRICA == "acc" else METRICA} (puntos)', fontsize=9)
fig.text(0.01, 0.005, 'Misma potencia de ruido en todas las condiciones; solo cambia la banda. Sombreado azul: '
         'banda que deja pasar el preprocesamiento de esa señal. Media entre sujetos con IC 95 % bootstrap.',
         fontsize=7.5, color='#6b6b66')
_h = {}
for ax in axes[0]:
    for h, l in zip(*ax.get_legend_handles_labels()):
        _h.setdefault(l, h)
_lab = [m for m in mods_b if m in _h]
fig.legend([_h[l] for l in _lab], _lab, frameon=False, fontsize=8.5, loc='upper center',
           ncol=len(_lab), bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
fig_path = os.path.join(ROB_DIR, f'robustez_bandas_{METRICA}.png')
fig.savefig(fig_path, dpi=200); fig.savefig(fig_path.replace('.png', '.pdf'))
plt.show()
print(f'Figura -> {fig_path}')
