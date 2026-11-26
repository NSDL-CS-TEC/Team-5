"""Loading and preprocessing: the cat/non-cat H5 files (parts 1-6) and the fingerprint data set (part 7)."""
import os

import h5py
import numpy as np
from PIL import Image


def load_dataset(train_path, test_path):
    """The course's load_dataset(), with the file paths as arguments. Labels have shape (1, m)."""
    with h5py.File(train_path, 'r') as train_dataset:
        train_set_x_orig = np.array(train_dataset['train_set_x'][:])   # your train set features
        train_set_y_orig = np.array(train_dataset['train_set_y'][:])   # your train set labels
    with h5py.File(test_path, 'r') as test_dataset:
        test_set_x_orig = np.array(test_dataset['test_set_x'][:])      # your test set features
        test_set_y_orig = np.array(test_dataset['test_set_y'][:])      # your test set labels
        classes = np.array(test_dataset['list_classes'][:])            # the list of classes

    train_set_y_orig = train_set_y_orig.reshape((1, train_set_y_orig.shape[0]))
    test_set_y_orig = test_set_y_orig.reshape((1, test_set_y_orig.shape[0]))
    return train_set_x_orig, train_set_y_orig, test_set_x_orig, test_set_y_orig, classes


def flatten(X_orig):
    """(m, num_px, num_px, 3) -> (num_px * num_px * 3, m): one column per image."""
    return X_orig.reshape(X_orig.shape[0], -1).T


def to_gray64(img, num_px):
    """Grayscale -> num_px x num_px -> replicated to 3 channels."""
    g = img.convert('L').resize((num_px, num_px))
    return np.stack([np.array(g)] * 3, axis=-1)


def _split(Xc, rng, frac=0.8):
    idx = rng.permutation(Xc.shape[0])
    k = int(frac * Xc.shape[0])
    return Xc[idx[:k]], Xc[idx[k:]]


def load_fingerprint_dataset(fp_dir, negatives_orig, num_px, seed=1, frac=0.8):
    """Part 7 of the notebook.

    Positive class: one random SOCOFing fingerprint from each of len(negatives_orig) different people.
    Negative class: the given pictures (every cat/non-cat image). All images are converted to
    grayscale num_px x num_px x 3, and each class is split frac / 1 - frac. The random draws are made
    in the same order as in the notebook, so the same images end up in the same sets."""
    rng = np.random.RandomState(seed)

    by_subject = {}
    for f in sorted(os.listdir(fp_dir)):
        by_subject.setdefault(f.split('__')[0], []).append(f)
    subjects = sorted(by_subject, key=int)
    n_per_class = negatives_orig.shape[0]
    chosen = [by_subject[s][rng.randint(len(by_subject[s]))] for s in rng.choice(subjects, n_per_class, replace=False)]
    fp_orig = np.array([to_gray64(Image.open(os.path.join(fp_dir, f)), num_px) for f in chosen])

    neg_orig = np.array([to_gray64(Image.fromarray(x), num_px) for x in negatives_orig])

    fp_tr, fp_te = _split(fp_orig, rng, frac)
    ng_tr, ng_te = _split(neg_orig, rng, frac)

    X_train_orig = np.concatenate([fp_tr, ng_tr])
    Y_train = np.concatenate([np.ones(len(fp_tr)), np.zeros(len(ng_tr))]).reshape(1, -1)
    X_test_orig = np.concatenate([fp_te, ng_te])
    Y_test = np.concatenate([np.ones(len(fp_te)), np.zeros(len(ng_te))]).reshape(1, -1)

    return {'fp_orig': fp_orig, 'neg_orig': neg_orig, 'fp_train': fp_tr, 'neg_train': ng_tr,
            'chosen_files': chosen,
            'X_train_flat': flatten(X_train_orig).astype(float), 'Y_train': Y_train,
            'X_test_flat': flatten(X_test_orig).astype(float), 'Y_test': Y_test}
