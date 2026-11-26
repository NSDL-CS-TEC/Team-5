"""Reads config.yaml. Relative paths are resolved against the folder that holds the YAML file."""
import os

import yaml

DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'config.yaml')


def load_config(path=None):
    path = os.path.abspath(path or DEFAULT_CONFIG)
    with open(path, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    root = os.path.dirname(path)
    for section, key in [('data', 'cat_train'), ('data', 'cat_test'), ('data', 'fingerprints_dir'),
                         ('output', 'results_dir'), ('output', 'figures_dir')]:
        value = cfg[section][key]
        if not os.path.isabs(value):
            cfg[section][key] = os.path.join(root, value)
    return cfg
