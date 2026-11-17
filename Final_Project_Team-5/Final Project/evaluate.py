"""Evalúa los modelos entrenados por train.py SIN reentrenar.

Etapas (en este orden con --stage all):
    tablas             tablas por fold, resumen por sujeto y tabla estilo artículo (EEG / EMG / fusión)
    verificar          recarga un checkpoint y comprueba que reproduce la métrica guardada
    robustez           ruido gaussiano blanco en inferencia (EEG, EMG o ambas; varios niveles)
    robustez_analisis  tablas, Wilcoxon pareado entre sujetos + Holm, IC bootstrap y figura
    compromiso         curva de compromiso en lambda y mejor lambda según dos criterios
    bandas             ruido de igual potencia restringido a bandas de frecuencia
    bandas_analisis    caída por banda, Friedman + W de Kendall, blanco vs filtrado y figura

Uso:
    python evaluate.py --stage all
    python evaluate.py --stage robustez_analisis compromiso
    python evaluate.py --stage all --export      # copia CSV y figuras finales a results/ y figures/
    python evaluate.py --stage all --from-results  # regenera tablas y figuras desde results/ (sin datos)

`robustez` y `bandas` son reanudables y solo evalúan sujetos que falten en su CSV.
"""
import argparse
import glob
import gzip
import os
import shutil

TODAS = ['tablas', 'verificar', 'robustez', 'robustez_analisis', 'compromiso', 'bandas', 'bandas_analisis']

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--config', default='config.yaml')
parser.add_argument('--stage', nargs='+', default=['all'], choices=TODAS + ['all'])
parser.add_argument('--subjects', nargs='*', help='sujetos a evaluar (por defecto, todos los de config.yaml)')
parser.add_argument('--export', action='store_true',
                    help='copia los resultados finales a results/ y las figuras a figures/')
parser.add_argument('--from-results', action='store_true',
                    help='usa los CSV incluidos en results/ (no requiere datos ni checkpoints)')
args = parser.parse_args()

os.environ['EEGEMG_CONFIG'] = args.config
os.environ.setdefault('MPLBACKEND', 'Agg')

from src.runner import ejecutar        # noqa: E402


def restaurar_desde_results(out_dir, rob_dir, results='results'):
    """Copia (y descomprime) los CSV de results/ a out_dir cuando faltan ahí. Permite regenerar
    todas las tablas y figuras de los análisis sin los datos crudos ni los checkpoints."""
    n = 0
    for src in glob.glob(os.path.join(results, '**', '*.csv*'), recursive=True):
        rel = os.path.relpath(src, results)
        dst_dir = rob_dir if rel.startswith('robustez_ruido') else out_dir
        dst = os.path.join(dst_dir, os.path.basename(src).removesuffix('.gz'))
        if os.path.exists(dst):
            continue
        os.makedirs(dst_dir, exist_ok=True)
        if src.endswith('.gz'):
            with gzip.open(src, 'rb') as fi, open(dst, 'wb') as fo:
                shutil.copyfileobj(fi, fo)
        else:
            shutil.copy2(src, dst)
        n += 1
    print(f'--from-results: {n} CSV restaurados desde {results}/ a {out_dir}/')


etapas = TODAS if 'all' in args.stage else [e for e in TODAS if e in args.stage]
if args.from_results:
    from src import config as _cfg
    restaurar_desde_results(_cfg.OUT_DIR, _cfg.ROB_DIR)
ns = ejecutar(etapas, subjects=args.subjects)


def exportar(out_dir, rob_dir, results='results', figures='figures', limite_mb=10):
    """Copia los CSV finales a results/ (comprime con gzip los > limite_mb) y las figuras a figures/."""
    os.makedirs(results, exist_ok=True)
    os.makedirs(figures, exist_ok=True)
    csvs = glob.glob(os.path.join(out_dir, '*.csv')) + glob.glob(os.path.join(rob_dir, '*.csv'))
    for src in csvs:
        sub = 'robustez_ruido' if os.path.dirname(src) == rob_dir else ''
        dst_dir = os.path.join(results, sub)
        os.makedirs(dst_dir, exist_ok=True)
        dst = os.path.join(dst_dir, os.path.basename(src))
        if os.path.getsize(src) > limite_mb * 1e6:
            with open(src, 'rb') as fi, gzip.open(dst + '.gz', 'wb') as fo:
                shutil.copyfileobj(fi, fo)
        else:
            shutil.copy2(src, dst)
    for src in glob.glob(os.path.join(rob_dir, '*.png')) + glob.glob(os.path.join(rob_dir, '*.pdf')):
        shutil.copy2(src, os.path.join(figures, os.path.basename(src)))
    print(f'Exportado: {len(csvs)} CSV -> {results}/, figuras -> {figures}/')


if args.export:
    exportar(ns['OUT_DIR'], ns['ROB_DIR'])
