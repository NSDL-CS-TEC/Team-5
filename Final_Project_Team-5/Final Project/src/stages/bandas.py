# ---------- correr (reanudable, igual que la celda de robustez) ----------
t0 = time.time()
df_band = pd.read_csv(BANDA_RAW_CSV, dtype={'subject': str}) if os.path.exists(BANDA_RAW_CSV) else pd.DataFrame()
requeridos = {'EEG unimodal', 'EMG unimodal'} | {f'Fusión λ={l:g}' for l in LAMBDA_LIST}
hechos_b = {s for s, d in df_band.groupby('subject') if requeridos <= set(d['modelo'])} if len(df_band) else set()
if len(df_band):
    df_band = df_band[df_band['subject'].isin(hechos_b)].reset_index(drop=True)
for s in subjects:
    if s in hechos_b or not os.path.exists(ruta_checkpoint(s)):
        continue
    df_band = pd.concat([df_band, pd.DataFrame(robustez_bandas_sujeto(s))], ignore_index=True)
    df_band.to_csv(BANDA_RAW_CSV, index=False)
    print(f'  sujeto {s} evaluado ({(time.time() - t0) / 60:.1f} min acumulados)')
print(f'Ruido por bandas: {df_band["subject"].nunique()} sujetos -> {BANDA_RAW_CSV}')
