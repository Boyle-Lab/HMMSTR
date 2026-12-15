"""End-to-end tests: model building, HMMSTR.process_read (align -> assign -> Viterbi -> counts)
and the command line (main) on the shipped 10-read AAAAG fasta."""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import ALPHABET, FLANK, HERE, SRC, data_path, rand_dna
from HMMSTR.HMMSTR import build_all, convert_to_fasta, process_read, read_my_file
from HMMSTR_utils.HMMSTR_utils import read_fasta, rev_comp

COLS = ["read_id", "strand", "align_score", "neg_log_likelihood", "subset_likelihood", "repeat_likelihood",
        "repeat_start", "repeat_end", "align_start", "align_end", "counts"]

# copy numbers called on the 10 shipped reads (flanking_size 30); they were not derived independently
PINNED_COUNTS = {
    "9cf795cc-179e-463e-b8d6-b2a75ae1daa7": 16.0,
    "2d8c3acf-4b65-4bab-8e5e-8adc8aaf52d7": 32.0,
    "ecdcaf89-c6f1-493d-b0f0-7da7dc3fb882": 30.0,
    "17c67315-2d23-46e7-8516-62f228d15079": 41.0,
    "e177a46f-3e7b-4f5c-ba05-6b6f13169c5e": 15.0,
    "49456530-2a7f-4411-8f60-2b31a0d3ec9a": 30.0,
    "7caec9eb-7a91-4fc0-80ec-bf01291e38c0": 23.0,
    "53560d3d-67a1-4f36-93f9-18a393a7187c": 71.0,
    "9063dd8a-91cb-4970-8d84-9c1c3e0622f8": 16.0,
    "f963a41e-ad41-4080-ba26-83e6fb2d9a0e": 17.0,
}
PINNED_STRANDS = {
    "9cf795cc-179e-463e-b8d6-b2a75ae1daa7": "reverse", "2d8c3acf-4b65-4bab-8e5e-8adc8aaf52d7": "forward",
    "ecdcaf89-c6f1-493d-b0f0-7da7dc3fb882": "reverse", "17c67315-2d23-46e7-8516-62f228d15079": "reverse",
    "e177a46f-3e7b-4f5c-ba05-6b6f13169c5e": "forward", "49456530-2a7f-4411-8f60-2b31a0d3ec9a": "forward",
    "7caec9eb-7a91-4fc0-80ec-bf01291e38c0": "reverse", "53560d3d-67a1-4f36-93f9-18a393a7187c": "reverse",
    "9063dd8a-91cb-4970-8d84-9c1c3e0622f8": "reverse", "f963a41e-ad41-4080-ba26-83e6fb2d9a0e": "forward",
}


def run_process_read(out, targets, header, seq, labelled=False, flank=FLANK, use_full=False):
    process_read(header, seq, ".hmm", "_revcomp.hmm", ".hidden_states.txt", "_revcomp.hidden_states.txt", out, targets,
                 out, "map-ont", 30, None, None, use_full, flank, labelled)


# ------------------------------------------------------------------ build_all / model files
def parse_hmm(path):
    lines = open(path).read().split("\n")
    M = int(lines[0].split()[1])
    N = int(lines[1].split()[1])
    assert lines[2] == "A:"
    A = np.array([[float(x) for x in l.split()] for l in lines[3 : 3 + N]])
    assert lines[3 + N] == "B:"
    B = np.array([[float(x) for x in l.split()] for l in lines[4 + N : 4 + 2 * N]])
    assert lines[4 + 2 * N] == "pi:"
    pi = np.array([float(x) for x in lines[5 + 2 * N].split()])
    return M, N, A, B, pi


@pytest.mark.parametrize("suffix", ["", "_revcomp"])
def test_build_all_writes_valid_hmm(built_models, suffix):
    M, N, A, B, pi = parse_hmm("%s_AAAAG%s.hmm" % (built_models, suffix))
    assert M == len(ALPHABET) == 5
    assert N == 3 * (FLANK + 5 + FLANK) + 2  # 3 states per model position plus start/end
    assert A.shape == (N, N) and B.shape == (N, M) and pi.shape == (N,)
    assert (A >= 0).all() and (B >= 0).all()
    assert pi.sum() == pytest.approx(1.0)
    # transition rows of every state that can be left sum to 1; the end state has no outgoing mass
    sums = A.sum(axis=1)
    assert np.all((np.abs(sums - 1) < 1e-6) | (sums == 0))
    assert (np.abs(sums - 1) < 1e-6).sum() >= N - 3
    # emission rows: match / insert / G states sum to 1, deletion states emit only the blank symbol with 0.25, E emits nothing
    bsums = B.sum(axis=1)
    assert np.all(np.isclose(bsums, 1) | np.isclose(bsums, 0.25) | (bsums == 0))
    assert (bsums == 0).sum() == 1


def test_build_all_hidden_states_file_matches_model(built_models):
    states = open(built_models + "_AAAAG.hidden_states.txt").read().split(".")
    _, N, _, _, _ = parse_hmm(built_models + "_AAAAG.hmm")
    assert len(states) == N
    assert states[0] == "G1" and states[-2:] == ["G2", "E"]
    for k in ("PM%d" % FLANK, "RM1", "RM5", "SM1", "SM%d" % FLANK):
        assert k in states
    assert "PM%d" % (FLANK + 1) not in states
    assert len(open(built_models + "_AAAAG_revcomp.hidden_states.txt").read().split(".")) == N


def test_build_all_trims_flanks_to_flanking_size(tmp_path, aaaag_targets):
    # the 200 bp flank in the input is cut to the last/first FLANK bases for the forward model
    out = str(tmp_path / "m")
    build_all(aaaag_targets.iloc[0], out, None, ALPHABET, None, None, None, 10)
    M, N, *_ = parse_hmm(out + "_AAAAG.hmm")
    assert N == 3 * (10 + 5 + 10) + 2


def test_read_my_file(tmp_path):
    p = tmp_path / "args.txt"
    p.write_text("targets_tsv\nin.tsv\nout\nreads.fa\n--cpus 4\n")
    assert read_my_file(str(p)) == ["targets_tsv", "in.tsv", "out", "reads.fa", "--cpus", "4"]


# ------------------------------------------------------------------ process_read wrapper
@pytest.mark.parametrize("strand", ["forward", "reverse"])
@pytest.mark.parametrize("n", [5, 20])
def test_process_read_synthetic_read_end_to_end(model_copy, aaaag_targets, strand, n):
    r = aaaag_targets.iloc[0]
    seq = rand_dna(300, 41) + r.prefix + "AAAAG" * n + r.suffix + rand_dna(300, 42)
    if strand == "reverse":
        seq = rev_comp(seq)
    run_process_read(model_copy, aaaag_targets, ">synth desc", seq)  # header: '>' and description are stripped
    d = pd.read_csv(model_copy + "_AAAAG_counts.txt", sep=" ", header=None, names=COLS)
    assert d.shape[0] == 1
    row = d.iloc[0]
    assert row.read_id == "synth" and row.strand == strand and row.counts == n
    assert row.align_score >= 60
    assert (row.align_start, row.align_end) == (300, 300 + 400 + 5 * n)
    assert row.repeat_end - row.repeat_start == 5 * n  # in subset coordinates shifted by subset_start
    assert os.path.exists(model_copy + "_AAAAG_labeled_seqs.txt")


def test_process_read_random_read_writes_nothing(model_copy, aaaag_targets):
    run_process_read(model_copy, aaaag_targets, ">noise", rand_dna(900, 99))
    assert not os.path.exists(model_copy + "_AAAAG_counts.txt")


def test_process_read_use_full_seq(model_copy, aaaag_targets):
    r = aaaag_targets.iloc[0]
    seq = rand_dna(40, 1) + r.prefix + "AAAAG" * 8 + r.suffix + rand_dna(40, 2)
    run_process_read(model_copy, aaaag_targets, ">full", seq, use_full=True)
    row = pd.read_csv(model_copy + "_AAAAG_counts.txt", sep=" ", header=None, names=COLS).iloc[0]
    assert row.counts == 8
    assert row.repeat_start == 40 + 200  # whole read is the Viterbi input, so coordinates are read coordinates
    assert row.repeat_end == 40 + 200 + 40


@pytest.fixture(scope="module")
def processed_ten(tmp_path_factory, aaaag_targets):
    d = tmp_path_factory.mktemp("ten")
    out = str(d / "r")
    os.makedirs(out + "_labelled_seqs")
    build_all(aaaag_targets.iloc[0], out, None, ALPHABET, None, None, None, FLANK)
    convert_to_fasta(aaaag_targets, out)
    with open(data_path("AAAAG_11012021_10.fa")) as fh:
        for h, s, ok in read_fasta(fh):
            run_process_read(out, aaaag_targets, h, s, labelled=True)
    return out


def test_ten_reads_counts_file_structure(processed_ten):
    d = pd.read_csv(processed_ten + "_AAAAG_counts.txt", sep=" ", header=None, names=COLS)
    assert len(d) == 10 and d.read_id.is_unique
    assert set(d.strand) <= {"forward", "reverse"}
    assert (d.neg_log_likelihood < 0).all() and (d.subset_likelihood < 0).all()
    assert (d.repeat_likelihood >= d.subset_likelihood).all()  # the repeat part is a sub-path of the subset path
    assert (d.repeat_end > d.repeat_start).all() and (d.align_end > d.align_start).all()
    # copy number = repeat length / 5 up to insertions: the repeat span in the read is within 25% of 5*count
    span = d.repeat_end - d.repeat_start
    assert (np.abs(span - 5 * d.counts) <= 0.25 * 5 * d.counts).all()
    assert (d.counts * 5 == (d.counts * 5).round()).all()


def test_ten_reads_pins_current_counts_and_strands(processed_ten):
    """pins the current output: copy number and strand called on the 10 shipped nanopore reads."""
    d = pd.read_csv(processed_ten + "_AAAAG_counts.txt", sep=" ", header=None, names=COLS).set_index("read_id")
    assert d.counts.to_dict() == PINNED_COUNTS
    assert d.strand.to_dict() == PINNED_STRANDS


def test_ten_reads_labelled_context_file_has_one_line_per_read(processed_ten):
    lines = open(processed_ten + "_labelled_seqs/AAAAG_context_labeled.txt").read().strip().split("\n")
    assert len(lines) == 10
    assert sorted(l.split(" ")[0] for l in lines) == sorted(PINNED_COUNTS)


def test_ten_reads_labeled_state_file_matches_counts(processed_ten):
    lab = [l.split("\t") for l in open(processed_ten + "_AAAAG_labeled_seqs.txt").read().strip().split("\n")]
    assert [l[0] for l in lab] == list(pd.read_csv(processed_ten + "_AAAAG_counts.txt", sep=" ", header=None)[0])
    for rid, states in lab:
        s = states.split(".")
        # the repeat count is the number of repeat states (insertions excluded) over the motif length
        n_repeat = sum(1 for x in s if x.startswith("R") and x[1] != "I")
        assert n_repeat / 5 == PINNED_COUNTS[rid]


# ------------------------------------------------------------------ command line
def run_cli(args, cwd):
    code = "import sys; sys.path.insert(0, %r); from HMMSTR.HMMSTR import main; main()" % SRC
    env = dict(os.environ, MPLBACKEND="Agg", OMP_NUM_THREADS="1")
    return subprocess.run([sys.executable, "-c", code] + args, cwd=cwd, capture_output=True, text=True, env=env)


@pytest.fixture(scope="module")
def cli_run(tmp_path_factory):
    d = tmp_path_factory.mktemp("cli")
    res = run_cli(["targets_tsv", data_path("AAAAG_input.txt"), str(d / "r"), data_path("AAAAG_11012021_10.fa"),
                   "--cpus", "1", "--flanking_size", str(FLANK), "--max_peaks", "1", "--save_intermediates",
                   "--peakcalling_method", "gmm"], str(d))
    assert res.returncode == 0, res.stderr
    return str(d / "r"), res


def test_cli_writes_expected_output_files(cli_run):
    out, res = cli_run
    for suffix in ("_genotype_calls.tsv", "_read_assignments.tsv", "_run_parameters.txt", "_run_input.txt",
                   "_AAAAG_counts.txt", "_AAAAG.hmm", "_AAAAG_revcomp.hmm", "_prefix.fa", "_suffix.fa"):
        assert os.path.exists(out + suffix), suffix
    assert "Genotyping run done" in res.stdout


def test_cli_genotype_call_is_consistent_with_counts(cli_run):
    out, _ = cli_run
    g = pd.read_csv(out + "_genotype_calls.tsv", sep="\t")
    assert g.shape[0] == 1 and g.name[0] == "AAAAG" and g.peak_calling_method[0] == "gmm"
    counts = np.array(list(PINNED_COUNTS.values()))
    assert g["A1:median"][0] == np.median(counts)
    assert g["A1:supporting_reads"][0] == 10 == g["num_supporting_reads"][0]
    assert g["A1:SD"][0] == pytest.approx(counts.std(ddof=1))


def test_cli_read_assignments_one_row_per_read(cli_run):
    out, _ = cli_run
    a = pd.read_csv(out + "_read_assignments.tsv", sep="\t")
    assert len(a) == 10 and set(a.read_id) == set(PINNED_COUNTS) and set(a.cluster_assignments) == {1}


def test_cli_run_parameters_records_arguments(cli_run):
    out, _ = cli_run
    params = dict(l.split(":", 1) for l in open(out + "_run_parameters.txt").read().strip().split("\n"))
    assert params["flanking_size"] == str(FLANK) and params["max_peaks"] == "1" and params["peakcalling_method"] == "gmm"


def test_cli_auto_method_and_kde_override(tmp_path):
    base = ["targets_tsv", data_path("AAAAG_input.txt"), str(tmp_path / "k"), data_path("AAAAG_11012021_10.fa"),
            "--cpus", "1", "--flanking_size", str(FLANK), "--max_peaks", "2"]
    res = run_cli(base + ["--peakcalling_method", "kde"], str(tmp_path))
    assert res.returncode == 0, res.stderr
    g = pd.read_csv(str(tmp_path / "k") + "_genotype_calls.tsv", sep="\t")
    assert g.peak_calling_method[0] == "kde"
    assert g["A1:supporting_reads"][0] + g["A2:supporting_reads"][0] == g["num_supporting_reads"][0]


def test_cli_rejects_missing_arguments(tmp_path):
    res = run_cli(["targets_tsv", "x.tsv"], str(tmp_path))
    assert res.returncode != 0 and "required" in res.stderr


def test_cli_help_lists_options(tmp_path):
    res = run_cli(["--help"], str(tmp_path))
    assert "--max_peaks" in res.stdout and "--flanking_size" in res.stdout
