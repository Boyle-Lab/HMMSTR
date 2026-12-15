"""Shared fixtures for the HMMSTR unit tests.

The tests import the packages under ``src/`` (run with ``PYTHONPATH=src``) and the
in-tree build of the ``c_files.hmm`` extension (``python setup.py build_ext --inplace``).
All data is small and lives in this directory or is generated in a tmp_path.
"""
import os
import random
import shutil
import sys

# headless plotting and pinned threads, before numpy / matplotlib import
os.environ.setdefault("MPLBACKEND", "Agg")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

ALPHABET = ["A", "T", "C", "G", ""]
FLANK = 30  # model flank length used by every model-building fixture (keeps models small)
STATE_SUFFIXES = (".hmm", "_revcomp.hmm", ".hidden_states.txt", "_revcomp.hidden_states.txt")


def data_path(name):
    return os.path.join(HERE, name)


def rand_dna(n, seed):
    rng = random.Random(seed)
    return "".join(rng.choice("ACGT") for _ in range(n))


def write_counts(path, counts, strands=None, extra=None):
    """Write a *_counts.txt file (space separated, no header, 11 columns) from a list of counts."""
    with open(path, "w") as f:
        for i, c in enumerate(counts):
            strand = strands[i] if strands else ("forward" if i % 2 == 0 else "reverse")
            f.write("read%d %s 100 -50.0 -20.0 -10.0 %d %d 0 500 %s\n" % (i, strand, 100 + i, 200 + i, float(c)))


def target_row(name="T", method=None, repeat="AAAAG"):
    """A targets-dataframe row: name, prefix, repeat, suffix (and peak_call_method at position 4)."""
    idx = ["name", "prefix", "repeat", "suffix"]
    vals = [name, "ACGT" * 10, repeat, "TGCA" * 10]
    if method is not None:
        idx.append("peak_call_method")
        vals.append(method)
    return pd.Series(vals, index=idx)


@pytest.fixture(scope="session")
def aaaag_targets():
    """The one-target input sheet shipped in tests/ (name, prefix(200bp), repeat AAAAG, suffix(200bp))."""
    return pd.read_csv(data_path("AAAAG_input.txt"), sep="\t")


@pytest.fixture(scope="session")
def built_models(tmp_path_factory, aaaag_targets):
    """Build the forward and reverse profile HMMs for AAAAG with FLANK-bp flanks; returns the out prefix."""
    from HMMSTR.HMMSTR import build_all, convert_to_fasta

    d = tmp_path_factory.mktemp("models")
    out = str(d / "m")
    for _, row in aaaag_targets.iterrows():
        build_all(row, out, None, ALPHABET, None, None, None, FLANK)
    convert_to_fasta(aaaag_targets, out)
    return out


@pytest.fixture()
def model_copy(built_models, tmp_path):
    """A private copy of the built model files (tests that write *_counts.txt etc. must not share them)."""
    out = str(tmp_path / "m")
    for fn in os.listdir(os.path.dirname(built_models)):
        shutil.copy(os.path.join(os.path.dirname(built_models), fn), tmp_path / fn)
    os.makedirs(out + "_labelled_seqs", exist_ok=True)
    return out


def pytest_configure(config):
    # pandas positional Series[int] access in the package emits FutureWarnings on every call
    config.addinivalue_line("filterwarnings", "ignore::FutureWarning")
    config.addinivalue_line("filterwarnings", "ignore::DeprecationWarning")
