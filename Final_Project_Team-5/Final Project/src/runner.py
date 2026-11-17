"""Ejecuta las etapas de análisis (src/stages/*.py) en un espacio de nombres compartido.

Cada etapa es el código de una celda del notebook original, sin cambios de lógica. Comparten
variables (por ejemplo, `compromiso` usa `df_subj` y `boot_ci` de `robustez_analisis`), por eso se
ejecutan en orden sobre el mismo diccionario.
"""
import os

STAGES_DIR = os.path.join(os.path.dirname(__file__), 'stages')

# etapa -> etapas que deben haberse ejecutado antes en el mismo espacio de nombres
REQUIERE = {
    'compromiso': ['robustez_analisis'],
    'bandas_analisis': ['robustez_analisis'],
}


def nuevo_espacio(subjects=None):
    from . import bands
    ns = {k: v for k, v in vars(bands).items() if not k.startswith('__')}
    ns['__name__'] = '__stage__'
    if subjects:
        ns['subjects'] = list(subjects)
    return ns


def ejecutar(etapas, subjects=None, ns=None):
    ns = nuevo_espacio(subjects) if ns is None else ns
    hechas = ns.setdefault('_etapas_hechas', [])
    for etapa in etapas:
        for previa in REQUIERE.get(etapa, []):
            if previa not in hechas:
                ejecutar([previa], ns=ns)
        ruta = os.path.join(STAGES_DIR, f'{etapa}.py')
        print(f'\n{"=" * 70}\nETAPA: {etapa}\n{"=" * 70}')
        with open(ruta, encoding='utf-8') as f:
            exec(compile(f.read(), ruta, 'exec'), ns)
        hechas.append(etapa)
    return ns
