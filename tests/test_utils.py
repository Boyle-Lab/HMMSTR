"""Tests for HMMSTR_utils: seq2int, rev_comp, readers, IQR helpers, generate_input_sheet and friends."""
import io

import numpy as np
import pandas as pd
import pytest

from HMMSTR_utils import HMMSTR_utils as U
from conftest import rand_dna


# ---------------------------------------------------------------- seq2int
@pytest.mark.parametrize(
    "seq,expected",
    [
        ("", ""),
        ("A", "1"),
        ("T", "2"),
        ("C", "3"),
        ("G", "4"),
        ("ATCG", "1 2 3 4"),
        ("AAAAG", "1 1 1 1 4"),
        ("acgt", "1 3 4 2"),  # lower case is upper-cased first
        ("GGGG", "4 4 4 4"),
    ],
)
def test_seq2int_known_values(seq, expected):
    assert U.seq2int(seq) == expected


def test_seq2int_unknown_characters_pass_through():
    # characters outside ATCG (e.g. N) are kept as the upper-case character itself
    assert U.seq2int("ANT") == "1 N 2"
    assert U.seq2int("nn") == "N N"


def test_seq2int_matches_reference_on_random_sequence():
    seq = rand_dna(500, seed=3)
    ref = " ".join({"A": "1", "T": "2", "C": "3", "G": "4"}[c] for c in seq)
    assert U.seq2int(seq) == ref
    assert len(U.seq2int(seq).split(" ")) == 500


def test_seq2int_output_has_no_leading_or_trailing_space():
    out = U.seq2int(rand_dna(20, seed=9))
    assert out == out.strip()


# ---------------------------------------------------------------- rev_comp
@pytest.mark.parametrize(
    "seq,expected",
    [("", ""), ("A", "T"), ("AACG", "CGTT"), ("ATCGN", "NCGAT"), ("GGGCCC", "GGGCCC")],
)
def test_rev_comp_known_values(seq, expected):
    assert U.rev_comp(seq) == expected


def test_rev_comp_is_an_involution():
    s = rand_dna(200, seed=4)
    assert U.rev_comp(U.rev_comp(s)) == s


def test_rev_comp_drops_unknown_characters():
    assert U.rev_comp("AXA") == "TT"


# ---------------------------------------------------------------- read_fasta / read_fastq
def test_read_fasta_basic_and_n_flag():
    fh = io.StringIO(">r1 desc\nACGT\nACGT\n>r2\nACNT\n>r3\nTTTT\n")
    out = list(U.read_fasta(fh))
    assert out == [(">r1 desc", "ACGTACGT", True), (">r2", "ACNT", False), (">r3", "TTTT", True)]


def test_read_fasta_skips_leading_junk_and_empty_input():
    assert list(U.read_fasta(io.StringIO("junk\n>a\nAC\n"))) == [(">a", "AC", True)]
    assert list(U.read_fasta(io.StringIO(""))) == []


def test_read_fasta_lowercase_n_is_flagged():
    assert list(U.read_fasta(io.StringIO(">a\nacnt\n"))) == [(">a", "acnt", False)]


def test_read_fastq_basic():
    fh = io.StringIO("@r1\nACGT\n+\nIIII\n@r2\nACNT\n+\nIIII\n")
    assert list(U.read_fastq(fh)) == [("@r1", "ACGT", True), ("@r2", "ACNT", False)]


def test_read_fastq_multiline_sequence_with_plus_separator():
    # sequence continues over two lines before '+', quality is one line
    fh = io.StringIO("@r1\nAC\nGT\n+\nIIII\n")
    assert list(U.read_fastq(fh)) == [("@r1", "ACGT", True)]


def test_read_fasta_on_shipped_file(tmp_path):
    from conftest import data_path

    with open(data_path("AAAAG_11012021_10.fa")) as fh:
        reads = list(U.read_fasta(fh))
    assert len(reads) == 10
    assert all(h.startswith(">") for h, _, _ in reads)
    assert all(set(s) <= set("ACGT") and len(s) > 500 for _, s, _ in reads)
    assert all(ok for _, _, ok in reads)


# ---------------------------------------------------------------- IQR helpers
def test_get_iqr_known_values():
    s = pd.Series(range(1, 101), dtype=float)  # quantile(.25)=25.75, quantile(.75)=75.25
    (q1, q3), (lo, hi) = U.get_IQR(s, 0.25)
    assert q1 == pytest.approx(25.75)
    assert q3 == pytest.approx(75.25)
    iqr = 75.25 - 25.75
    assert lo == pytest.approx(25.75 - 1.5 * iqr)
    assert hi == pytest.approx(75.25 + 1.5 * iqr)


def test_get_iqr_quantile_argument():
    s = pd.Series(range(0, 11), dtype=float)  # 0..10
    (q1, q3), _ = U.get_IQR(s, 0.1)
    assert (q1, q3) == (pytest.approx(1.0), pytest.approx(9.0))


def test_remove_outlier_iqr_splits_series():
    s = pd.Series([10, 10, 11, 11, 12, 12, 11, 10, 11, 50], dtype=float)
    kept, outliers = U.remove_outlier_IQR(s, 0.25)
    assert sorted(outliers.tolist()) == [50.0]
    assert 50.0 not in kept.dropna().tolist()
    assert len(kept.dropna()) == 9


def test_remove_outlier_iqr_no_outliers_in_constant_data():
    s = pd.Series([5.0] * 8)
    kept, outliers = U.remove_outlier_IQR(s, 0.25)
    assert len(kept.dropna()) == 8
    assert len(outliers) == 0


def test_throw_low_cov_keeps_only_freq_above_one():
    df = pd.DataFrame({"counts": [1, 2, 3], "freq": [1, 2, 5]})
    out = U.throw_low_cov(df)
    assert out.counts.tolist() == [2, 3]


def test_remove_flanking_outliers_threshold_is_mean_minus_one_sd():
    # flanking likelihood = subset - repeat
    df = pd.DataFrame(
        {
            "read_id": list("abcdef"),
            "subset_likelihood": [-10.0, -11.0, -12.0, -10.5, -11.5, -100.0],
            "repeat_likelihood": [0.0] * 6,
        }
    )
    final, outlier_ids = U.remove_flanking_outliers(df.copy())
    fl = df.subset_likelihood - df.repeat_likelihood
    thresh = fl.mean() - fl.std()
    assert set(final.read_id) == set(df.read_id[fl > thresh])
    assert list(outlier_ids) == ["f"]


# ---------------------------------------------------------------- read_model_params
def test_read_model_params_transitions_and_background(tmp_path):
    p = tmp_path / "t.tsv"
    p.write_text("a\tb\n0.25\t0.75\n")
    assert U.read_model_params(str(p), "transitions") == {"a": 0.25, "b": 0.75}
    bg = U.read_model_params(str(p), "background")
    assert bg == {"a": 0.25, "b": 0.75, "": 0}


def test_read_model_params_emissions_and_repeat(tmp_path):
    p = tmp_path / "e.tsv"
    p.write_text("\tA\tG\tC\tT\nA\t0.7\t0.1\t0.1\t0.1\nG\t0.1\t0.7\t0.1\t0.1\nC\t0.1\t0.1\t0.7\t0.1\nT\t0.1\t0.1\t0.1\t0.7\n")
    em = U.read_model_params(str(p), "emissions")
    assert em["A"]["A"] == pytest.approx(0.7)
    assert em["G"]["A"] == pytest.approx(0.1)
    rep = U.read_model_params(str(p), "repeat")
    assert set(rep["A"].keys()) == {"A", "G", "C", "T", ""}
    assert rep["A"][""] == 0  # blank (deletion) row added with zeros


# ---------------------------------------------------------------- generate_input_sheet
@pytest.fixture()
def tiny_ref(tmp_path):
    chr1 = rand_dna(600, seed=11)
    chr2 = rand_dna(400, seed=12)
    fa = tmp_path / "ref.fa"
    fa.write_text(">chr1\n%s\n>chr2\n%s\n" % (chr1, chr2))
    sizes = tmp_path / "ref.sizes"
    sizes.write_text("chr1\t600\nchr2\t400\n")
    return str(fa), str(sizes), {"chr1": chr1, "chr2": chr2}, tmp_path


def _bed(tmp_path, rows):
    p = tmp_path / "t.bed"
    p.write_text("".join("\t".join(str(x) for x in r) + "\n" for r in rows))
    return str(p)


def test_generate_input_sheet_four_columns(tiny_ref):
    fa, sizes, seqs, d = tiny_ref
    bed = _bed(d, [("chr1", 200, 230, "AGC")])
    df = U.generate_input_sheet(bed, sizes, fa, flanking_length=50)
    assert list(df.columns) == ["name", "prefix", "repeat", "suffix"]
    assert df.name.tolist() == ["chr1:200-230"]
    assert df.prefix.tolist() == [seqs["chr1"][150:200]]
    assert df.suffix.tolist() == [seqs["chr1"][230:280]]
    assert df.repeat.tolist() == ["AGC"]


def test_generate_input_sheet_five_columns_uses_given_name(tiny_ref):
    fa, sizes, seqs, d = tiny_ref
    bed = _bed(d, [("chr2", 100, 120, "CA", "myname"), ("chr1", 300, 310, "T", "other")])
    df = U.generate_input_sheet(bed, sizes, fa, flanking_length=40)
    assert df.name.tolist() == ["myname", "other"]
    assert df.prefix.tolist() == [seqs["chr2"][60:100], seqs["chr1"][260:300]]
    assert df.suffix.tolist() == [seqs["chr2"][120:160], seqs["chr1"][310:350]]


def test_generate_input_sheet_clips_flank_at_chromosome_ends(tiny_ref):
    fa, sizes, seqs, d = tiny_ref
    bed = _bed(d, [("chr1", 20, 40, "AG", "left"), ("chr2", 370, 390, "AG", "right")])
    df = U.generate_input_sheet(bed, sizes, fa, flanking_length=100)
    left = df[df.name == "left"].iloc[0]
    right = df[df.name == "right"].iloc[0]
    assert left.prefix == seqs["chr1"][0:20]  # prefix_start clipped to 0
    assert left.suffix == seqs["chr1"][40:140]
    assert right.prefix == seqs["chr2"][270:370]
    assert right.suffix == seqs["chr2"][390:400]  # suffix_end clipped to chromosome length


def test_generate_input_sheet_default_flank_is_200(tiny_ref):
    fa, sizes, seqs, d = tiny_ref
    bed = _bed(d, [("chr1", 300, 320, "A", "x")])
    df = U.generate_input_sheet(bed, sizes, fa)
    assert len(df.prefix[0]) == 200
    assert len(df.suffix[0]) == 200


def test_generate_input_sheet_bad_column_count_returns_none(tiny_ref, capsys):
    fa, sizes, seqs, d = tiny_ref
    bed = _bed(d, [("chr1", 300, 320)])
    assert U.generate_input_sheet(bed, sizes, fa, flanking_length=10) is None
    assert "unexpected number of columns" in capsys.readouterr().out


# ---------------------------------------------------------------- sort_outputs / sort_alleles / sort_read_assign_alleles
def _geno_row(boot=False):
    d = {
        "name": "T",
        "A1:median": 30.0, "A1:mode": 30.0, "A1:SD": 1.0, "A1:supporting_reads": 10,
        "A2:median": 10.0, "A2:mode": 10.0, "A2:SD": 2.0, "A2:supporting_reads": 20,
        "num_supporting_reads": 30, "bandwidth": -1, "peak_calling_method": "gmm",
    }
    if boot:
        d["A1:median_CI"] = (28, 32)
        d["A2:median_CI"] = (9, 11)
    return pd.Series(d)


def test_sort_outputs_orders_alleles_smallest_first():
    out = U.sort_outputs(_geno_row(), 2, False, False)
    assert out["A1:median"] == 10.0 and out["A2:median"] == 30.0
    assert out["A1:supporting_reads"] == 20 and out["A2:supporting_reads"] == 10
    assert out["A1:SD"] == 2.0
    assert list(out.index)[:2] == ["name", "A1:median"]
    assert list(out.index)[-3:] == ["num_supporting_reads", "bandwidth", "peak_calling_method"]


def test_sort_outputs_with_bootstrap_columns():
    out = U.sort_outputs(_geno_row(boot=True), 2, True, False)
    assert out["A1:median_CI"] == (9, 11)
    assert out["A2:median_CI"] == (28, 32)


def test_sort_read_assign_alleles_relabels_clusters_to_closest_genotype_allele():
    geno = pd.DataFrame({"name": ["T"], "A1:median": [10.0], "A2:median": [30.0]})
    ra = pd.DataFrame(
        {
            "name": ["T"] * 6,
            "counts": [29.0, 30.0, 31.0, 10.0, 10.0, 11.0],
            "cluster_assignments": [1, 1, 1, 2, 2, 2],  # labelled the wrong way round
        }
    )
    out = U.sort_read_assign_alleles(ra, geno, 2)
    assert out.cluster_assignments.tolist() == [2, 2, 2, 1, 1, 1]
