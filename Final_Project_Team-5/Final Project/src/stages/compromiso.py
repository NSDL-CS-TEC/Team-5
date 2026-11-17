# =======================================================
# CURVA DE COMPROMISO EN λ: ¿CUÁL ES EL MEJOR?  (correr después de la celda de análisis)
# =======================================================
# Para cada λ (y los unimodales como referencia) resume, por sujeto y luego entre sujetos:
#   Limpio | Prom. ruido EMG | Prom. ruido EEG | Prom. ruido en ambas | MU_EEG (limpio)
# Criterios para elegir λ (se reportan los dos; deben declararse en el reporte ANTES de mirar):
#   - Promedio de escenarios: media de las 4 condiciones (limpio + 3 ruidos), mismo peso a cada una.
#   - Peor falla de una señal (maximin): min(ruido EEG, ruido EMG). Responde a "si alguna de las dos
#     señales falla, ¿qué tan mal le va al modelo?". (Ruido en ambas no entra: es la peor condición
#     para todos los modelos y el criterio se reduciría a esa columna.)
ESCENARIOS = {'limpio': 'Limpio', 'emg': 'Ruido EMG', 'eeg': 'Ruido EEG', 'both': 'Ruido ambas'}

# ---------- 1) tabla por sujeto: una fila por (sujeto, modelo) ----------
lim = (df_subj[(df_subj['noise_var'] == 0) & (df_subj['target'] == NOISE_TARGETS[0])]
       .set_index(['subject', 'modelo'])[METRICA].rename('limpio'))
ruido = df_avg.pivot_table(index=['subject', 'modelo'], columns='target', values=METRICA)
por_sujeto = pd.concat([lim, ruido], axis=1)[list(ESCENARIOS)]
por_sujeto['promedio'] = por_sujeto[list(ESCENARIOS)].mean(axis=1)
por_sujeto['peor_caso'] = por_sujeto[['eeg', 'emg']].min(axis=1)

res = pd.read_csv(os.path.join(OUT_DIR, RESULTS_CSV), dtype={'subject': str})
mu = (res.groupby(['subject', 'lambda_L_max'])['MU_EEG'].mean().reset_index())
mu['modelo'] = mu['lambda_L_max'].map(lambda l: f'Fusión λ={l:g}')
por_sujeto = por_sujeto.join(mu.set_index(['subject', 'modelo'])['MU_EEG'])
por_sujeto.to_csv(os.path.join(ROB_DIR, f'compromiso_por_sujeto_{METRICA}.csv'))

# ---------- 2) tabla resumen: media [IC 95 %] entre sujetos ----------
cols = list(ESCENARIOS) + ['promedio', 'peor_caso']
filas = []
for modelo in orden:
    d = por_sujeto.xs(modelo, level='modelo')
    fila = {'modelo': modelo}
    for c in cols:
        lo, hi = boot_ci(d[c])
        fila[c] = d[c].mean(); fila[f'{c}_lo'] = lo; fila[f'{c}_hi'] = hi
    fila['MU_EEG'] = d['MU_EEG'].mean() if d['MU_EEG'].notna().any() else np.nan
    filas.append(fila)
comp = pd.DataFrame(filas).set_index('modelo')
comp.to_csv(os.path.join(ROB_DIR, f'compromiso_resumen_{METRICA}.csv'))

vista = (100 * comp[cols]).round(1)
vista.columns = [ESCENARIOS.get(c, c) for c in list(ESCENARIOS)] + ['Promedio', 'Peor falla 1 señal']
vista['MU_EEG'] = comp['MU_EEG'].round(3)
print(f'{METRICA.upper()} (%) media entre sujetos (n={por_sujeto.index.get_level_values(0).nunique()})')
print(vista.to_string())

# ---------- 3) mejor λ según cada criterio + prueba contra λ=0 ----------
fus = comp.loc[fusiones]
for crit, nombre in (('promedio', 'Promedio de escenarios'), ('peor_caso', 'Peor falla de una señal (maximin)')):
    mejor = fus[crit].idxmax()
    a = por_sujeto.xs(mejor, level='modelo')[crit]
    b = por_sujeto.xs(ref_fusion, level='modelo')[crit]
    a, b = a.align(b, join='inner')
    diff = (a - b).values
    p = 1.0 if np.allclose(diff, 0) else wilcoxon(a.values, b.values).pvalue
    lo, hi = boot_ci(diff)
    print(f'\n{nombre}: mejor = {mejor} ({100 * fus.loc[mejor, crit]:.1f} %)')
    if mejor != ref_fusion:
        print(f'   vs {ref_fusion}: Δ = {100 * diff.mean():+.2f} pts [IC 95 % {100 * lo:+.2f}, {100 * hi:+.2f}], '
              f'gana en {(diff > 0).sum()}/{len(diff)} sujetos, Wilcoxon p = {p:.2e}')

# ¿Qué λ gana en cada sujeto? (heterogeneidad)
for crit in ('promedio', 'peor_caso'):
    gan = (por_sujeto.loc[(slice(None), fusiones), crit].unstack('modelo')[fusiones].idxmax(axis=1)
           .value_counts().reindex(fusiones, fill_value=0))
    print(f'\nMejor λ por sujeto ({crit}): ' + ', '.join(f'{k.split("=")[1]}: {v}' for k, v in gan.items()))

# ---------- 4) figura: accuracy por escenario vs λ  |  MU_EEG vs λ ----------
color_esc = {'limpio': '#2a78d6', 'emg': '#eb6834', 'eeg': '#1baf7a', 'both': '#eda100'}
marca_esc = {'limpio': 'o', 'emg': 's', 'eeg': '^', 'both': 'D'}
xs = np.arange(len(fusiones))
xlab = [m.split('=')[1] for m in fusiones]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.9), gridspec_kw={'width_ratios': [2.2, 1]})
for c in ESCENARIOS:
    ax1.fill_between(xs, 100 * fus[f'{c}_lo'], 100 * fus[f'{c}_hi'], color=color_esc[c], alpha=0.12, lw=0)
    ax1.plot(xs, 100 * fus[c], color=color_esc[c], marker=marca_esc[c], ms=5, lw=2, label=ESCENARIOS[c])
for c in ('promedio', 'peor_caso'):          # anillo en el mejor λ de cada criterio
    i = int(np.argmax(fus[c].values))
    ax1.plot(xs[i], 100 * fus[c].iloc[i], 'o', ms=11, mfc='none', mec='#3a3a38', mew=1.4, zorder=5)
ax1.plot(xs, 100 * fus['promedio'], color='#3a3a38', ls=':', lw=1.5, label='Promedio de escenarios')
ax1.plot(xs, 100 * fus['peor_caso'], color='#3a3a38', ls='--', lw=1.5, label='Peor falla de una señal')
ax1.set_xticks(xs, xlab); ax1.set_xlabel('λ (fuerza de la regularización MU)', fontsize=9)
ax1.set_ylabel(f'{"Accuracy" if METRICA == "acc" else METRICA.upper()} (%)', fontsize=9)
ax1.legend(frameon=False, fontsize=7.5, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.16))
mu_ci = [boot_ci(por_sujeto.xs(m, level='modelo')['MU_EEG'].dropna()) for m in fusiones]
ax2.fill_between(xs, [c[0] for c in mu_ci], [c[1] for c in mu_ci], color='#2a78d6', alpha=0.15, lw=0)
ax2.plot(xs, fus['MU_EEG'], color='#2a78d6', marker='o', ms=5, lw=2)
ax2.axhline(MU_TARG, color='#9a9a94', ls='--', lw=1); ax2.text(xs[0], MU_TARG + 0.015, 'objetivo', fontsize=7.5, color='#6b6b66')
ax2.set_xticks(xs, xlab); ax2.set_xlabel('λ', fontsize=9); ax2.set_ylabel('MU_EEG (limpio)', fontsize=9)
ax2.set_ylim(0, 0.6)
for ax in (ax1, ax2):
    ax.grid(axis='y', color='#e4e4e0', lw=0.8); ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
fig.text(0.01, 0.005, 'Media entre sujetos con IC 95 % bootstrap. Ruido: promedio sobre σ² > 0. '
         'Anillos: mejor λ según cada criterio (líneas negras).',
         fontsize=7.5, color='#6b6b66')
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig_path = os.path.join(ROB_DIR, f'compromiso_lambda_{METRICA}.png')
fig.savefig(fig_path, dpi=200); fig.savefig(fig_path.replace('.png', '.pdf'))
plt.show()
print(f'Figura -> {fig_path}')
