"""Builds data/cifar10_{train,test}.npz from a folder tree <root>/{train,test}/<class>/*.jpg
(e.g. git clone --depth 1 https://github.com/YoongiKim/CIFAR-10-images data/cifar_imgs)."""
import sys, os, glob
import numpy as np
from PIL import Image

root = sys.argv[1] if len(sys.argv) > 1 else 'data/cifar_imgs'
classes = sorted(os.listdir(f'{root}/train'))
for split in ('train', 'test'):
    X, Y = [], []
    for ci, c in enumerate(classes):
        for f in sorted(glob.glob(f'{root}/{split}/{c}/*.jpg')):
            X.append(np.asarray(Image.open(f).convert('RGB'))); Y.append(ci)
    np.savez(f'data/cifar10_{split}.npz', X=np.stack(X), y=np.array(Y, dtype=np.int64), classes=np.array(classes))
    print(split, len(Y))
