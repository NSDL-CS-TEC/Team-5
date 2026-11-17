"""Procesamiento de un sujeto (folds x barrido de lambda) y recarga de modelos guardados."""
from .diagnostics import *

# =======================================================
# PROCESAR UN SUJETO — folds (o splits MCCV) × barrido de lambda_L
# =======================================================
def _tensores(X_eeg, X_emg, y, idx):
    idx = np.asarray(idx)
    return (torch.tensor(X_eeg[idx], dtype=torch.float32),
            torch.tensor(X_emg[idx], dtype=torch.float32),
            torch.tensor(y[idx], dtype=torch.long))


def procesar_sujeto(folder, ckpts):
    print(f'\n{"=" * 60}\nProcesando sujeto: {folder}\n{"=" * 60}')
    X_eeg, X_emg, y, n_clean, groups = cargar_datos_sujeto(folder)
    data_hash = hash_datos(X_eeg, X_emg, y, groups)
    print(f'  Trials limpios: {n_clean} | ventanas: {len(y)} (reposo={int((y == 0).sum())}, movimiento={int((y == 1).sum())})')

    splits = crear_splits(y, groups)
    for k, s in enumerate(splits):
        print(f'  Fold {k}: train={len(s["train"])} val={len(s["val"])} test={len(s["test"])} '
              f'(test: {int(y[s["test"]].sum())} movimiento / {len(s["test"]) - int(y[s["test"]].sum())} reposo)')

    # --- checkpoint existente (solo se reutiliza si los DATOS son idénticos) ---
    path = ruta_checkpoint(folder)
    ck = None
    if RESUME and os.path.exists(path):
        try:
            ck = cargar_checkpoint(path)
            if ck.get('data_hash') != data_hash:
                print('  [!] El checkpoint existente se hizo con otros datos; se ignora y se reentrena.')
                ck = None
            else:
                print(f'  Checkpoint existente cargado: {path}')
        except Exception as e:
            print(f'  [!] No se pudo leer el checkpoint ({e}); se reentrena.')
            ck = None
    if ck is None:
        ck = {'format_version': 1, 'subject': folder, 'data_hash': data_hash, 'folds': {}}
    ck['config'] = config_dict()
    ck['n_samples'], ck['n_trials'] = int(len(y)), int(n_clean)
    ckpts[folder] = ck

    for k in range(N_FOLDS):
        fold_dir = ruta_fold(folder, k)
        os.makedirs(fold_dir, exist_ok=True)
        # Todo lo que se imprime en este fold (incluido el verbose época a época) también va a
        # EMB_DIR/sub-XXX/fold_K/verbose_foldK.log, junto a los embeddings.
        with TeeLog(os.path.join(fold_dir, f'verbose_fold{k}.log')):
            procesar_fold(folder, k, splits[k], ck, ckpts, path, X_eeg, X_emg, y, n_clean, data_hash, fold_dir)

    guardar_ckpt(ck, path)
    regenerar_csvs(ckpts)
    return ck


def procesar_fold(folder, k, sp, ck, ckpts, path, X_eeg, X_emg, y, n_clean, data_hash, fold_dir):
    t0 = time.time()
    seed_k = CV_SEED + k
    print(f'\n  ===== Fold {k} (CV_MODE={CV_MODE}, semilla {seed_k}) | train={len(sp["train"])} '
          f'val={len(sp["val"])} test={len(sp["test"])} =====')
    fold = ck['folds'].setdefault(str(k), {'fusion': {}})
    if fold.get('split') != sp:        # otro reparto de datos -> lo guardado ya no vale
        fold.clear()
        fold.update({'split': sp, 'fusion': {}})

    Xe_tr, Xm_tr, y_tr = _tensores(X_eeg, X_emg, y, sp['train'])
    Xe_va, Xm_va, y_va = _tensores(X_eeg, X_emg, y, sp['val'])
    Xe_te, Xm_te, y_te = _tensores(X_eeg, X_emg, y, sp['test'])

    # ---------- 1) pre-entrenamiento unimodal (una vez por fold) ----------
    sig_u = firma({'arch': ARCH_TAG, 'seed': seed_k, 'emb_pool': list(EMB_POOL), 'pretrain_epochs': PRETRAIN_EPOCHS,
                   'patience': PATIENCE, 'batch_size': BATCH_SIZE, 'lr': LR,
                   'split': sp, 'data': data_hash})
    uni = fold.get('unimodal')
    if RESUME and uni is not None and uni.get('sig') == sig_u:
        print(f'\n  --- Fold {k}: extractores unimodales reutilizados del checkpoint ---')
    else:
        print(f'\n  --- Fold {k}: pre-entrenando extractores unimodales ---')
        m_eeg, m_emg = pretrain_unimodal(Xe_tr, Xm_tr, y_tr, Xe_va, Xm_va, y_va, seed=seed_k)
        uni = {'sig': sig_u,
               'eeg_state': estado_cpu(m_eeg.state_dict()), 'emg_state': estado_cpu(m_emg.state_dict()),
               'metrics': {'val_acc_eeg': acc_unimodal(m_eeg, Xe_va, y_va),
                          'val_acc_emg': acc_unimodal(m_emg, Xm_va, y_va),
                          'test_acc_eeg': acc_unimodal(m_eeg, Xe_te, y_te),
                          'test_acc_emg': acc_unimodal(m_emg, Xm_te, y_te)}}
        fold['unimodal'] = uni
        fold['fusion'] = {}                   # las fusiones anteriores dependían de otros backbones
        guardar_ckpt(ck, path)
    um = uni['metrics']
    um_full = metricas_unimodal(uni, Xe_te, Xm_te, y_te)      # AUC, F1, Precision, kappa por modalidad
    print(f'    Unimodal test -> EEG: acc={um["test_acc_eeg"]:.3f} auc={um_full["unimodal_auc_eeg"]:.3f} '
          f'f1={um_full["unimodal_f1_eeg"]:.3f} prec={um_full["unimodal_precision_eeg"]:.3f} '
          f'kappa={um_full["unimodal_kappa_eeg"]:.3f}')
    print(f'                     EMG: acc={um["test_acc_emg"]:.3f} auc={um_full["unimodal_auc_emg"]:.3f} '
          f'f1={um_full["unimodal_f1_emg"]:.3f} prec={um_full["unimodal_precision_emg"]:.3f} '
          f'kappa={um_full["unimodal_kappa_emg"]:.3f}')
    bb_eeg, bb_emg = extraer_backbone(uni['eeg_state']), extraer_backbone(uni['emg_state'])

    # ---------- 1b) embeddings congelados (caché en EMB_DIR) ----------
    usar_emb = bool(USE_EMBEDDING_CACHE and FREEZE_BACKBONES)
    raw = {'train': (Xe_tr, Xm_tr, y_tr), 'val': (Xe_va, Xm_va, y_va), 'test': (Xe_te, Xm_te, y_te)}
    if usar_emb:
        data_in = embeddings_fold(folder, k, sig_u, bb_eeg, bb_emg, raw, sp)
    else:
        data_in = raw       # sin caché: la fusión procesa las señales completas (más lento)
        if USE_EMBEDDING_CACHE and not FREEZE_BACKBONES:
            print('    [!] USE_EMBEDDING_CACHE requiere FREEZE_BACKBONES=True; se entrena sin caché.')

    if RUN_DIAGNOSTICS:
        diagnostico_fusion({'X_eeg_train_t': Xe_tr, 'X_emg_train_t': Xm_tr, 'y_train_t': y_tr,
                            'X_eeg_val_t': Xe_va, 'X_emg_val_t': Xm_va, 'y_val_t': y_va,
                            'backbone_eeg_state': bb_eeg, 'backbone_emg_state': bb_emg}, seed=seed_k)

    # ---------- 2) fusión con MU para cada lambda_L ----------
    for lam in LAMBDA_LIST:
        lk = f'{lam:g}'
        sig_f = firma({'uni': sig_u, 'lambda': float(lam), 'beta': BETA, 'delta': DELTA,
                       'warmup_unit': WARMUP_UNIT, 'mu_targ': MU_TARG, 'focus': FOCUS,
                       'fusion_epochs': FUSION_EPOCHS, 'patience': PATIENCE,
                       'freeze': bool(FREEZE_BACKBONES), 'hidden_units': HIDDEN_UNITS,
                       'batch_size': BATCH_SIZE, 'lr': LR})
        ent = fold['fusion'].get(lk)
        if RESUME and ent is not None and ent.get('sig') == sig_f:
            # Entrada ya entrenada: solo se completan las métricas nuevas (Precision y las
            # unimodales) y el reporte, SIN reentrenar (los pesos están en el checkpoint).
            net = None
            if 'fusion_precision' not in ent['metrics'] or any(c not in ent['metrics'] for c in um_full):
                if 'fusion_precision' not in ent['metrics']:
                    net = red_desde_entrada(ent, bb_eeg, bb_emg, usar_emb)
                    mt = evaluate_fusion(net, data_in['test'][0], data_in['test'][1], data_in['test'][2])
                    ent['metrics']['fusion_precision'] = float(mt['precision'])
                ent['metrics'].update(um_full)
                guardar_ckpt(ck, path)
                regenerar_csvs(ckpts)
            r = ent['metrics']
            print(f'    Fold {k} | λ_L_max={lam:<7g} | (reutilizado) Acc:{r["fusion_acc"]:.3f} '
                  f'MU_EEG:{r["MU_EEG"]:.3f} MU_EMG:{r["MU_EMG"]:.3f}')
            if not os.path.exists(ruta_reporte(fold_dir, lk)):
                net = red_desde_entrada(ent, bb_eeg, bb_emg, usar_emb) if net is None else net
                escribir_reporte_fusion(fold_dir, lk, ent, net, data_in, sp)
            continue

        # Reseed ANTES de construir el modelo: las decision layers se inicializan de forma
        # IDÉNTICA para cada lambda_L_max de este fold.
        torch.manual_seed(seed_k)
        model = LateFusionModel(pretrained_eeg_backbone=bb_eeg, pretrained_emg_backbone=bb_emg,
                                freeze_backbones=FREEZE_BACKBONES).to(device)
        net = EmbeddingFusionView(model) if usar_emb else model   # la vista comparte las decision layers
        # DataLoader fresco por lambda: mismo orden de mini-batches para todos los lambdas del fold.
        loader = DataLoader(TensorDataset(*data_in['train']), batch_size=BATCH_SIZE, shuffle=True,
                            generator=torch.Generator().manual_seed(seed_k))
        net, info = train_fusion_mu(
            net, loader, lambda_L_max=lam, mu_targ=MU_TARG, focus=FOCUS,
            num_epochs=FUSION_EPOCHS, seed=seed_k, beta=BETA, delta=DELTA, warmup_unit=WARMUP_UNIT,
            X_eeg_val=data_in['val'][0], X_emg_val=data_in['val'][1], y_val=data_in['val'][2],
            patience=PATIENCE, verbose=VERBOSE_TRAINING, tag=f'{folder} fold={k}')

        Xe_t, Xm_t, y_t = data_in['test']
        m = evaluate_fusion(net, Xe_t, Xm_t, y_t)
        MU_EEG, MU_EMG, L_base = compute_MU(net, Xe_t, Xm_t, y_t, n_shuffles=10, seed=seed_k)
        MU_focus = MU_EEG if FOCUS == 'eeg' else MU_EMG
        row = {
            'subject': folder, 'fold': k, 'lambda_L_max': float(lam),
            'n_train': len(sp['train']), 'n_val': len(sp['val']), 'n_test': len(sp['test']),
            'epochs_clean': int(n_clean),
            **{f'fusion_{name}': float(v) for name, v in m.items()},
            'L_base': float(L_base), 'MU_EEG': float(MU_EEG), 'MU_EMG': float(MU_EMG),
            'MU_targ': float(MU_TARG), 'MU_abs_err': float(abs(MU_focus - MU_TARG)),
            'collapsed': bool(m['acc'] < COLLAPSE_THRESHOLD),
            'best_epoch': info['best_epoch'], 'epochs_run': info['epochs_run'],
            'unimodal_acc_eeg': um['test_acc_eeg'], 'unimodal_acc_emg': um['test_acc_emg'],
            'unimodal_val_acc_eeg': um['val_acc_eeg'], 'unimodal_val_acc_emg': um['val_acc_emg'],
            **um_full,
            'beta': float(BETA), 'delta': float(DELTA), 'warmup_unit': WARMUP_UNIT,
            'pretrain_epochs': PRETRAIN_EPOCHS, 'fusion_epochs': FUSION_EPOCHS, 'patience': PATIENCE,
            'freeze_backbones': bool(FREEZE_BACKBONES), 'hidden_units': int(HIDDEN_UNITS),
            'emb_pool': 'x'.join(str(v) for v in EMB_POOL), 'cv_seed': CV_SEED, 'cv_mode': CV_MODE,
            'sig': sig_f,
        }
        # `model` es el LateFusionModel completo (backbones + decision): su state_dict es el
        # mismo que antes del caché, así que el checkpoint y las celdas de recarga no cambian.
        ent = {'sig': sig_f, 'lambda_L_max': float(lam),
               'state_dict': estado_cpu(model.state_dict()),
               'metrics': row, 'history': info['history']}
        fold['fusion'][lk] = ent
        guardar_ckpt(ck, path)           # pesos + configuración
        regenerar_csvs(ckpts)            # resultados + historial
        print(f'    Fold {k} | λ_L_max={lam:<7g} | Acc:{row["fusion_acc"]:.3f} AUC:{row["fusion_auc"]:.3f} '
              f'F1:{row["fusion_f1"]:.3f} Prec:{row["fusion_precision"]:.3f} Kappa:{row["fusion_kappa"]:.3f} | '
              f'MU_EEG:{row["MU_EEG"]:.3f} MU_EMG:{row["MU_EMG"]:.3f}'
              f'{"  <- COLAPSO" if row["collapsed"] else ""}')
        escribir_reporte_fusion(fold_dir, lk, ent, net, data_in, sp)
    print(f'  Fold {k} terminado en {(time.time() - t0) / 60:.1f} min')


# =======================================================
# CARGA Y RE-EVALUACIÓN DE MODELOS GUARDADOS
# =======================================================
def cargar_datos_cache(subject):
    z = np.load(os.path.join(OUT_DIR, DATA_CACHE_NAME.format(subject=subject)))
    return z['X_eeg'], z['X_emg'], z['y'], z['groups']


def _verificar_arquitectura(ck):
    arch = ck['config'].get('arch', 'legacy_elu_bn')   # checkpoints anteriores: ELU antes de BatchNorm
    if arch != ARCH_TAG:
        raise ValueError(f"El checkpoint se entrenó con la arquitectura '{arch}' y el notebook usa "
                         f"'{ARCH_TAG}': los pesos darían resultados distintos. Reentrena (RESUME lo hace solo).")


def reconstruir_modelo_fusion(ck, fold, lam):
    """Devuelve el LateFusionModel entrenado (modo eval) del fold y lambda indicados."""
    _verificar_arquitectura(ck)
    cfg = ck['config']
    ent = ck['folds'][str(fold)]['fusion'][f'{lam:g}']
    model = LateFusionModel(freeze_backbones=cfg['freeze_backbones'],
                            hidden_units=cfg['hidden_units'], emb_pool=tuple(cfg['emb_pool']))
    model.load_state_dict(ent['state_dict'])
    return model.to(device).eval()


def reconstruir_unimodal(ck, fold, modalidad):
    """modalidad: 'eeg' o 'emg'. Devuelve el UnimodalClassifier (backbone + fc) en modo eval."""
    _verificar_arquitectura(ck)
    cfg = ck['config']
    model = UnimodalClassifier(emb_pool=tuple(cfg['emb_pool']))
    model.load_state_dict(ck['folds'][str(fold)]['unimodal'][f'{modalidad}_state'])
    return model.to(device).eval()


def evaluar_checkpoint(ck, fold, lam, X_eeg, X_emg, y, split='test', n_shuffles=10):
    """Re-evalúa un modelo guardado sobre el split indicado ('train', 'val' o 'test') de su fold."""
    idx = np.asarray(ck['folds'][str(fold)]['split'][split])
    Xe, Xm, yy = _tensores(X_eeg, X_emg, y, idx)
    model = reconstruir_modelo_fusion(ck, fold, lam)
    m = evaluate_fusion(model, Xe, Xm, yy)
    mu_eeg, mu_emg, L = compute_MU(model, Xe, Xm, yy, n_shuffles=n_shuffles,
                                   seed=ck['config']['cv_seed'] + fold)
    return {**m, 'MU_EEG': mu_eeg, 'MU_EMG': mu_emg, 'L_base': L}

__all__ = [n for n in dir() if not n.startswith('__')]
