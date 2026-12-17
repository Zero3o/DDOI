import random

import numpy as np


def zipsame(*seqs):
    L = len(seqs[0])
    assert all(len(seq) == L for seq in seqs[1:])
    return zip(*seqs)


def set_global_seeds(i):
    try:
        import tensorflow as tf
    except ImportError:
        pass
    else:
        tf.compat.v1.set_random_seed(i)
    np.random.seed(i)
    random.seed(i)
