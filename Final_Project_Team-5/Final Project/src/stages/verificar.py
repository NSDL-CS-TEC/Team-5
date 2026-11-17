# Ejemplo: recargar el modelo del fold 0 / primer lambda y comprobar que reproduce el resultado guardado
demo_subject = subjects[0]
demo_path = ruta_checkpoint(demo_subject)
if os.path.exists(demo_path):
    ck = cargar_checkpoint(demo_path)
    X_eeg_c, X_emg_c, y_c, groups_c = cargar_datos_cache(demo_subject)
    print('Config guardada:', {k: ck['config'][k] for k in ('beta', 'delta', 'warmup_unit', 'mu_targ', 'hidden_units', 'emb_pool')})
    demo_fold, demo_lam = 0, ck['config']['lambda_list'][0]
    ent = ck['folds'][str(demo_fold)]['fusion'][f'{demo_lam:g}']
    r = evaluar_checkpoint(ck, demo_fold, demo_lam, X_eeg_c, X_emg_c, y_c)
    print(f'Fold {demo_fold}, λ_L={demo_lam:g}')
    print(f'  Re-evaluado: acc={r["acc"]:.4f}  MU_EEG={r["MU_EEG"]:.4f}')
    print(f'  Guardado   : acc={ent["metrics"]["fusion_acc"]:.4f}  MU_EEG={ent["metrics"]["MU_EEG"]:.4f}')
else:
    print(f'Aún no existe {demo_path}: corre primero el loop principal.')