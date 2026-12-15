"""Tests for the Viterbi path: c_files.hmm (Cython/C), the test_hmm_cython.py script that
process_read runs as a subprocess, and Process_Read.run_viterbi end to end.

Independent oracle: a read that is exactly ``prefix[-FLANK:] + motif*n + suffix[:FLANK]`` must be
called as n copies, with the repeat spanning bases FLANK .. FLANK + n*len(motif), on either strand.
"""
import ctypes
import os
import subprocess
import sys

import pandas as pd
import pytest

from conftest import ALPHABET, FLANK, SRC, rand_dna
from HMMSTR.HMMSTR import build_all
from HMMSTR_utils.HMMSTR_utils import rev_comp, seq2int
from process_read.process_read import Process_Read
from process_vit_res.process_vit_res import label_states

SCRIPT = os.path.join(SRC, "c_files", "test_hmm_cython.py")


def run_script(model, seq, repeat_len, prefix_idx):
    """Run test_hmm_cython.py the way Process_Read.run_viterbi does; returns stdout."""
    cmd = [sys.executable, SCRIPT, model, str(len(seq.split(" "))), seq, str(repeat_len), str(prefix_idx)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    return res.stdout


@pytest.fixture(scope="module")
def perfect_read(built_models, aaaag_targets):
    row = aaaag_targets.iloc[0]
    def make(n):
        return row.prefix[-FLANK:] + "AAAAG" * n + row.suffix[:FLANK]
    return make


def test_script_output_format(built_models, perfect_read):
    sub = perfect_read(3)
    out = run_script(built_models + "_AAAAG.hmm", seq2int(sub), 5, 3 * FLANK + 1)
    lines = out.split("\n")
    assert lines[0].startswith("Viterbi  MLE log prob = ")
    mle = float(lines[0].split(" ")[6])
    assert mle < 0
    assert lines[1] == "Optimal state sequence:"
    path = [int(x) for x in lines[3].split()]
    ints = [int(x) for x in lines[4].split()]
    decs = [int(x) for x in lines[5].split()]
    # T_new is the length of the state path, which is one state per base plus one per deletion state used
    assert lines[2] == "T= %d" % len(path)
    assert len(path) >= len(sub)
    assert len(ints) == len(decs) == len(path)
    assert lines[6] == ""
    assert all(-1000 < d <= 0 for d in decs)


def test_script_state_path_labels_a_perfect_read(built_models, perfect_read):
    sub = perfect_read(4)
    out = run_script(built_models + "_AAAAG.hmm", seq2int(sub), 5, 3 * FLANK + 1)
    states = open(built_models + "_AAAAG.hidden_states.txt").readline().split(".")
    labeled, pointers, mle = label_states(out, states)
    assert len(labeled) >= len(sub)
    # prefix states first (FLANK of them), then the repeat (20 states), then the suffix; no insertions
    assert labeled[pointers["P"]].startswith("P") and labeled[pointers["R"]].startswith("R")
    assert pointers["I"] == []
    assert pointers["R"] - pointers["P"] == FLANK
    assert pointers["S"] - pointers["R"] == 5 * 4


def test_script_missing_model_file_reports_error_and_no_output(tmp_path):
    cmd = [sys.executable, SCRIPT, str(tmp_path / "nope.hmm"), "3", "1 2 3", "1", "1"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.stdout == ""
    assert "not found" in res.stderr


def test_in_process_run_main_matches_script(built_models, perfect_read, capfd):
    from c_files import hmm as c_hmm
    sub = perfect_read(5)
    seq = seq2int(sub)
    expected = run_script(built_models + "_AAAAG.hmm", seq, 5, 3 * FLANK + 1)
    c_hmm.run_main(built_models + "_AAAAG.hmm", str(len(sub)), seq, "5", str(3 * FLANK + 1))
    ctypes.CDLL(None).fflush(None)  # the C code writes through stdio
    got = capfd.readouterr().out
    assert got == expected


def test_run_main_is_repeatable(built_models, perfect_read, capfd):
    from c_files import hmm as c_hmm
    seq = seq2int(perfect_read(6))
    args = (built_models + "_AAAAG.hmm", str(len(perfect_read(6))), seq, "5", str(3 * FLANK + 1))
    c_hmm.run_main(*args)
    ctypes.CDLL(None).fflush(None)
    first = capfd.readouterr().out
    c_hmm.run_main(*args)
    ctypes.CDLL(None).fflush(None)
    assert capfd.readouterr().out == first != ""


def test_run_main_pins_mle_of_perfect_three_copy_read(built_models, perfect_read):
    """pins the current output: MLE log probability of the default-parameter AAAAG model on a perfect 3-copy read."""
    out = run_script(built_models + "_AAAAG.hmm", seq2int(perfect_read(3)), 5, 3 * FLANK + 1)
    assert float(out.split("\n")[0].split(" ")[6]) == pytest.approx(-10.4586, abs=1e-4)


# ------------------------------------------------------------------ Process_Read.run_viterbi
def vit_read(read_id, seq, motif, strand, name):
    """A Process_Read with target_info set by hand (the read is already the subset handed to Viterbi)."""
    s = seq if strand == "forward" else rev_comp(seq)
    p = Process_Read.__new__(Process_Read)
    p.read_id = read_id
    p.seq = s
    p.target_info = {
        name: dict(
            repeat=motif, strand=strand, subset=s, subset_start=0, subset_end=len(s) - 1,
            prefix_mapq=60, suffix_mapq=20, align_start=7, align_end=len(s) + 7,
        )
    }
    return p


def run_vit(p, out, labelled=False):
    return p.run_viterbi(".hmm", "_revcomp.hmm", ".hidden_states.txt", "_revcomp.hidden_states.txt", out, out, FLANK, labelled)


def read_counts_line(out, name, i=-1):
    return open("%s_%s_counts.txt" % (out, name)).read().strip().split("\n")[i].split(" ")


@pytest.mark.parametrize("strand", ["forward", "reverse"])
@pytest.mark.parametrize("n", [1, 3, 10, 25])
def test_run_viterbi_counts_perfect_aaaag_reads(model_copy, perfect_read, n, strand):
    out = model_copy
    assert run_vit(vit_read("rid", perfect_read(n), "AAAAG", strand, "AAAAG"), out)
    f = read_counts_line(out, "AAAAG")
    assert f[0] == "rid" and f[1] == strand
    assert int(f[2]) == 80  # prefix_mapq + suffix_mapq
    assert float(f[-1]) == n
    assert (int(f[6]), int(f[7])) == (FLANK, FLANK + 5 * n)  # repeat_start, repeat_end
    assert (int(f[8]), int(f[9])) == (7, len(perfect_read(n)) + 7)  # align_start, align_end are passed through
    assert float(f[3]) < 0  # MLE
    assert float(f[4]) <= float(f[5]) + 1e-9 or float(f[4]) < 0  # subset / repeat likelihoods are log-scale
    labels = open(out + "_AAAAG_labeled_seqs.txt").read().strip().split("\n")[-1].split("\t")
    assert labels[0] == "rid"
    assert len(labels[1].split(".")) >= len(perfect_read(n))


@pytest.mark.parametrize(
    "motif,n",
    [("A", 12), ("CA", 8), ("CAG", 12), ("ACGTCC", 6), ("GGCCCG", 9), ("ACAGT", 4)],
)
@pytest.mark.parametrize("strand", ["forward", "reverse"])
def test_run_viterbi_counts_other_motifs(tmp_path, motif, n, strand):
    pre, suf = rand_dna(100, 2), rand_dna(100, 3)
    out = str(tmp_path / "o")
    os.makedirs(out + "_labelled_seqs")
    build_all(pd.Series(["T", pre, motif, suf]), out, None, ALPHABET, None, None, None, FLANK)
    seq = pre[-FLANK:] + motif * n + suf[:FLANK]
    assert run_vit(vit_read("r", seq, motif, strand, "T"), out)
    f = read_counts_line(out, "T")
    assert float(f[-1]) == n
    assert (int(f[6]), int(f[7])) == (FLANK, FLANK + len(motif) * n)


def test_run_viterbi_repeat_unit_deletion_is_counted_as_fewer_copies(model_copy, aaaag_targets):
    row = aaaag_targets.iloc[0]
    seq = row.prefix[-FLANK:] + "AAAAG" * 9 + row.suffix[:FLANK]
    run_vit(vit_read("r", seq, "AAAAG", "forward", "AAAAG"), model_copy)
    assert float(read_counts_line(model_copy, "AAAAG")[-1]) == 9


@pytest.mark.parametrize(
    "variant", ["AAAAG" * 4 + "AATAG" + "AAAAG" * 5, "AAAAG" * 4 + "AAAG" + "AAAAG" * 5, "AAAAG" * 4 + "AAAACG" + "AAAAG" * 5]
)
def test_run_viterbi_single_base_errors_inside_repeat_keep_copy_number(model_copy, aaaag_targets, variant):
    # substitution, 1-base deletion, 1-base insertion in one unit of a 10-copy repeat
    row = aaaag_targets.iloc[0]
    seq = row.prefix[-FLANK:] + variant + row.suffix[:FLANK]
    run_vit(vit_read("r", seq, "AAAAG", "forward", "AAAAG"), model_copy)
    assert float(read_counts_line(model_copy, "AAAAG")[-1]) == 10


def test_run_viterbi_appends_one_line_per_call(model_copy, perfect_read):
    for i, n in enumerate([2, 4, 6]):
        run_vit(vit_read("r%d" % i, perfect_read(n), "AAAAG", "forward", "AAAAG"), model_copy)
    lines = open(model_copy + "_AAAAG_counts.txt").read().strip().split("\n")
    assert [l.split(" ")[0] for l in lines] == ["r0", "r1", "r2"]
    assert [float(l.split(" ")[-1]) for l in lines] == [2, 4, 6]
    assert len(open(model_copy + "_AAAAG_labeled_seqs.txt").read().strip().split("\n")) == 3


def test_run_viterbi_no_targets_returns_false(model_copy):
    p = Process_Read.__new__(Process_Read)
    p.target_info = {}
    assert run_vit(p, model_copy) is False
    p.target_info = None
    assert run_vit(p, model_copy) is False
    assert not os.path.exists(model_copy + "_AAAAG_counts.txt")


def test_run_viterbi_output_labelled_seqs_writes_context_file(model_copy, perfect_read):
    run_vit(vit_read("rid", perfect_read(3), "AAAAG", "forward", "AAAAG"), model_copy, labelled=True)
    f = model_copy + "_labelled_seqs/AAAAG_context_labeled.txt"
    line = open(f).read().rstrip("\n")
    import re
    plain = re.sub(r"\x1b\[[0-9;]*m", "", line)
    read = perfect_read(3)
    assert plain.startswith("rid forward ")
    # the context is the read (deleted model positions are drawn as blanks): it ends with the read's tail
    assert plain.endswith(read[2:])
    assert len(plain) - len("rid forward ") >= len(read)


def test_run_viterbi_two_targets_in_one_read(tmp_path):
    out = str(tmp_path / "o")
    os.makedirs(out + "_labelled_seqs")
    pre1, suf1, pre2, suf2 = (rand_dna(100, s) for s in (21, 22, 23, 24))
    build_all(pd.Series(["T1", pre1, "CAG", suf1]), out, None, ALPHABET, None, None, None, FLANK)
    build_all(pd.Series(["T2", pre2, "AAAAG", suf2]), out, None, ALPHABET, None, None, None, FLANK)
    s1 = pre1[-FLANK:] + "CAG" * 7 + suf1[:FLANK]
    s2 = pre2[-FLANK:] + "AAAAG" * 5 + suf2[:FLANK]
    p = Process_Read.__new__(Process_Read)
    p.read_id = "multi"
    p.seq = s1
    p.target_info = {
        "T1": dict(repeat="CAG", strand="forward", subset=s1, subset_start=0, subset_end=len(s1) - 1, prefix_mapq=60, suffix_mapq=60, align_start=0, align_end=1),
        "T2": dict(repeat="AAAAG", strand="forward", subset=s2, subset_start=0, subset_end=len(s2) - 1, prefix_mapq=60, suffix_mapq=60, align_start=0, align_end=1),
    }
    assert run_vit(p, out)
    assert float(read_counts_line(out, "T1")[-1]) == 7
    assert float(read_counts_line(out, "T2")[-1]) == 5


def test_run_viterbi_uses_subset_start_for_repeat_coordinates(model_copy, perfect_read):
    p = vit_read("rid", perfect_read(5), "AAAAG", "forward", "AAAAG")
    p.target_info["AAAAG"]["subset_start"] = 1000
    run_vit(p, model_copy)
    f = read_counts_line(model_copy, "AAAAG")
    assert (int(f[6]), int(f[7])) == (1000 + FLANK, 1000 + FLANK + 25)
