"""Entrena, para cada sujeto y fold, los extractores unimodales (EEGNet) y la fusión tardía con
cada lambda de mu.lambda_list. Guarda pesos, métricas, MU e historial en output.out_dir.

Uso:
    python train.py                              # los 43 sujetos de config.yaml
    python train.py --subjects 001 002           # solo algunos sujetos
    python train.py --config otra_config.yaml

Es reanudable (runtime.resume: true): lo ya entrenado con la misma configuración se reutiliza.
Al terminar regenera las tablas de resultados (etapa `tablas`).
"""
import argparse
import os
import time

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--config', default='config.yaml', help='ruta del archivo de configuración')
parser.add_argument('--subjects', nargs='*', help='sujetos a procesar (por defecto, todos los de config.yaml)')
args = parser.parse_args()

os.environ['EEGEMG_CONFIG'] = args.config
os.environ.setdefault('MPLBACKEND', 'Agg')

from src import pipeline as P          # noqa: E402  (la configuración se lee al importar)
from src.runner import ejecutar        # noqa: E402

subjects = args.subjects or P.subjects
print(f'Dispositivo: {P.device} | sujetos: {len(subjects)} | lambdas: {P.LAMBDA_LIST}')
print(f'{P.CV_MODE=} {P.N_FOLDS=} {P.CV_SEED=} {P.BETA=} {P.DELTA=} {P.WARMUP_UNIT=} {P.USE_EMBEDDING_CACHE=}')

t0 = time.time()
ckpts = {}
for folder in subjects:
    P.procesar_sujeto(folder, ckpts)
    print(f'  Resultados  -> {os.path.join(P.OUT_DIR, P.RESULTS_CSV)}')
    print(f'  Pesos+config-> {P.ruta_checkpoint(folder)}')
print(f'\nENTRENAMIENTO COMPLETADO en {(time.time() - t0) / 60:.1f} min')

ejecutar(['tablas'], subjects=subjects)
