# ---------- correr (reanudable: los sujetos ya evaluados se leen del CSV) ----------
t0 = time.time()
df_rob = pd.read_csv(ROB_RAW_CSV, dtype={'subject': str}) if os.path.exists(ROB_RAW_CSV) else pd.DataFrame()
# Un sujeto cuenta como hecho solo si ya tiene TODOS los modelos de LAMBDA_LIST; si faltan (p. ej. se
# agregaron λ nuevos) se reevalúa completo. El ruido es determinista: los λ previos dan lo mismo.
requeridos = {'EEG unimodal', 'EMG unimodal'} | {f'Fusión λ={l:g}' for l in LAMBDA_LIST}
hechos = {s for s, d in df_rob.groupby('subject') if requeridos <= set(d['modelo'])} if len(df_rob) else set()
if len(df_rob):
    df_rob = df_rob[df_rob['subject'].isin(hechos)].reset_index(drop=True)
for s in subjects:
    if s in hechos or not os.path.exists(ruta_checkpoint(s)):
        continue
    df_rob = pd.concat([df_rob, pd.DataFrame(robustez_sujeto(s))], ignore_index=True)
    df_rob.to_csv(ROB_RAW_CSV, index=False)
    print(f'  sujeto {s} evaluado ({(time.time() - t0) / 60:.1f} min acumulados)')
print(f'Robustez: {df_rob["subject"].nunique()} sujetos -> {ROB_RAW_CSV}')
