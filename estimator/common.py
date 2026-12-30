"""Public roles selected after evaluation. Both original log-odds estimators are unchanged."""
from functools import lru_cache
from itertools import combinations
from hashlib import sha256
import numpy as np

PRIMARY = "L0"
EXTENSION = "L4"
TARGET = {PRIMARY: (1, 0), EXTENSION: (1, 4)}
COND = ("near", "ordinary")
SEEDS = tuple(range(42, 47))
REPS = 30

def digest(x):
    return sha256(x).hexdigest()
