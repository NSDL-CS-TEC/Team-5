# =======================================================
# TABLAS ESTILO PAPER (Tablas 5-6: una fila por fold) + RESUMEN + TABLA ESTILO ARTÍCULO
# =======================================================
df_res = pd.read_csv(os.path.join(OUT_DIR, RESULTS_CSV), dtype={'subject': str})
for subj in df_res['subject'].unique():
    for lam, d in df_res[df_res['subject'] == subj].groupby('lambda_L_max'):
        print(f'\nSujeto {subj} | λ_L = {lam:g} | MU_targ(EEG) = {MU_TARG}')
        cols = ['fold', 'fusion_acc', 'fusion_auc', 'fusion_f1', 'fusion_precision', 'fusion_kappa',
                'MU_EEG', 'MU_EMG', 'collapsed']
        t = d[[c for c in cols if c in d.columns]].copy()
        for c in ['fusion_acc', 'fusion_f1', 'fusion_precision', 'MU_EEG', 'MU_EMG']:
            if c in t:
                t[c] = (100 * t[c]).round(1)
        for c in ['fusion_auc', 'fusion_kappa']:
            if c in t:
                t[c] = t[c].round(3)
        t = t.rename(columns={'fold': 'Fold', 'fusion_acc': 'Acc. (%)', 'fusion_auc': 'AUC',
                              'fusion_f1': 'F1 (%)', 'fusion_precision': 'Prec. (%)',
                              'fusion_kappa': 'Kappa', 'MU_EEG': 'MU_EEG (%)',
                              'MU_EMG': 'MU_EMG (%)', 'collapsed': 'Colapso'})
        print(t.to_string(index=False))

print('\n' + '=' * 60 + '\nRESUMEN (media ± SD entre folds)\n' + '=' * 60)
df_sum = pd.read_csv(os.path.join(OUT_DIR, SUMMARY_CSV), dtype={'subject': str})
cols = ['subject', 'lambda_L_max', 'n_folds', 'n_collapsed', 'acc_mean', 'acc_std',
        'fusion_auc_mean', 'fusion_f1_mean', 'fusion_precision_mean', 'fusion_kappa_mean',
        'acc_mean_noncollapsed', 'MU_EEG_mean', 'MU_EEG_std', 'MU_abs_err_mean']
print(df_sum[[c for c in cols if c in df_sum.columns]].round(3).to_string(index=False))

# ---- Tabla estilo artículo: EEG unimodal vs EMG unimodal vs fusión, media ± SD entre folds/splits ----
METRICAS = [('acc', 'Accuracy'), ('auc', 'AUC'), ('f1', 'F1'), ('precision', 'Precision'), ('kappa', 'Cohen kappa')]


def _media_sd(s):
    s = s.dropna()
    if len(s) == 0:
        return 'n/d'
    return f'{s.mean():.3f} ± {s.std(ddof=1):.3f}' if len(s) > 1 else f'{s.mean():.3f}'


filas = []
for (subj, lam), d in df_res.groupby(['subject', 'lambda_L_max']):
    for modelo, patron in [('EEG unimodal', 'unimodal_{m}_eeg'), ('EMG unimodal', 'unimodal_{m}_emg'),
                           ('Fusión (λ_L=%g)' % lam, 'fusion_{m}')]:
        fila = {'subject': subj, 'lambda_L_max': lam, 'modelo': modelo, 'n': len(d)}
        for m, etq in METRICAS:
            col = patron.format(m=m)
            fila[etq] = _media_sd(d[col]) if col in d.columns else 'n/d'
        filas.append(fila)
df_art = pd.DataFrame(filas)
df_art.to_csv(os.path.join(OUT_DIR, 'tabla_estilo_articulo_MU_CV5.csv'), index=False)
print('\n' + '=' * 60 + f'\nESTILO ARTÍCULO (media ± SD entre {"splits MCCV" if CV_MODE == "mccv" else "folds"})\n' + '=' * 60)
print(df_art.to_string(index=False))