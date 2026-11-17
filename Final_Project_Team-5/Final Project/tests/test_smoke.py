"""Prueba de humo: train.py y evaluate.py corren de punta a punta sobre datos sintéticos, generan
todas las salidas y un checkpoint recargado reproduce la métrica guardada."""
import os
import subprocess
import sys

import pandas as pd

from conftest import CONFIG_PATH, REPO, TMP, CFG

OUT = os.path.join(TMP, CFG['output']['out_dir'])
ROB = os.path.join(OUT, 'robustez_ruido')


def _correr(*args):
    r = subprocess.run([sys.executable, *args, '--config', CONFIG_PATH], cwd=TMP,
                       capture_output=True, text=True, env={**os.environ, 'PYTHONWARNINGS': 'ignore'})
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


def test_entrenamiento_y_evaluacion_completos():
    _correr(os.path.join(REPO, 'train.py'))
    res = pd.read_csv(os.path.join(OUT, CFG['output']['results_csv']), dtype={'subject': str})
    assert len(res) == 3 * 2 * 2                      # sujetos x folds x lambdas
    assert res['MU_EEG'].between(0, 1).all()

    out = _correr(os.path.join(REPO, 'evaluate.py'), '--stage', 'all')
    linea_re = [l for l in out.splitlines() if 'Re-evaluado' in l][0]
    linea_gu = [l for l in out.splitlines() if 'Guardado' in l][0]
    assert linea_re.split(':', 1)[1].strip() == linea_gu.split(':', 1)[1].strip()
    for f in ('robustez_folds.csv', 'pruebas_wilcoxon_acc.csv', 'compromiso_resumen_acc.csv',
              'robustez_bandas_folds.csv', 'bandas_friedman_acc.csv',
              'robustez_acc.png', 'compromiso_lambda_acc.png', 'robustez_bandas_acc.png'):
        assert os.path.exists(os.path.join(ROB, f)), f
