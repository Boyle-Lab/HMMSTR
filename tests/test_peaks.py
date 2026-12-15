"""Tests for peak calling on fixed counts files: decide_method, KDE_cluster, GMMStats and call_peaks.

Determinism: sklearn's GaussianMixture is not seeded in the package, so GMM tests use max_peaks=1
or well separated modes and assert only quantities that do not depend on the random start.
"""
import os

import numpy as np
import pandas as pd
import pytest

from conftest import target_row, write_counts
from GMM_stats.GMM_stats import GMMStats
from HMMSTR.HMMSTR import call_peaks, decide_method
from KDE_stats.KDE_stats import KDE_cluster

UNI = [20] * 8 + [21] * 5 + [19] * 4 + [22] * 2 + [18] * 2  # 21 reads, one mode
BI = [10] * 12 + [11] * 5 + [9] * 3 + [30] * 10 + [31] * 4 + [29] * 3  # 37 reads, two well separated modes
OUT = [10] * 10 + [11] * 8 + [12] * 8 + [30]  # tight cluster plus one outlier
TIGHT = [20] * 6 + [21] * 5 + [22] * 4  # data width 2


def reference_method(counts):
    """The documented decision rule, restated from the 3 cases in decide_method's comments."""
    c = pd.Series(counts, dtype=float)
    q1, q3 = c.quantile(0.10), c.quantile(0.90)
    qr_width = q3 - q1
    lo, hi = q1 - 1.5 * qr_width, q3 + 1.5 * qr_width
    width = c.max() - c.min()
    outliers = (c <= lo).sum() > 0 or (c >= hi).sum() > 0
    if width < 4 or (qr_width <= 3 and width < 2 * qr_width):
        return "kde"
    if qr_width <= 4 and outliers:
        return "kde_throw_outliers"
    return "gmm"


@pytest.fixture()
def out(tmp_path):
    return str(tmp_path / "x")


def counts_file(out, name, counts, **kw):
    write_counts("%s_%s_counts.txt" % (out, name), counts, **kw)


# ------------------------------------------------------------------ decide_method
def test_decide_method_missing_counts_file_is_none(out):
    assert decide_method(target_row("nofile"), out, "_counts.txt") is None


@pytest.mark.parametrize(
    "counts,expected",
    [
        (TIGHT, "kde"),  # data width < 4
        (UNI, "gmm"),
        (BI, "gmm"),
        (OUT, "kde_throw_outliers"),
        ([5] * 9, "kde"),
    ],
)
def test_decide_method_known_cases(out, counts, expected):
    counts_file(out, "T", counts)
    assert decide_method(target_row("T"), out, "_counts.txt") == expected


def test_decide_method_matches_reference_rule_on_random_distributions(out):
    rng = np.random.RandomState(0)
    for i in range(40):
        kind = i % 4
        if kind == 0:
            c = rng.poisson(rng.randint(5, 60), size=rng.randint(10, 60))
        elif kind == 1:
            c = np.concatenate([rng.poisson(12, 30), rng.poisson(35, 25)])
        elif kind == 2:
            c = np.concatenate([rng.poisson(20, 40), [60, 3]])
        else:
            c = rng.randint(15, 19, size=30)
        counts_file(out, "R%d" % i, c)
        assert decide_method(target_row("R%d" % i), out, "_counts.txt") == reference_method(c), i


# ------------------------------------------------------------------ KDE_cluster
def test_kde_cluster_discards_zero_counts_and_missing_file(out):
    counts_file(out, "T", [0, 0, 12, 12, 13])
    k = KDE_cluster(target_row("T"), out, "_counts.txt", False, False)
    assert k.data.counts.tolist() == [12.0, 12.0, 13.0]
    assert KDE_cluster(target_row("none"), out, "_counts.txt", False, False).data is None
    counts_file(out, "Z", [0, 0, 0])
    assert KDE_cluster(target_row("Z"), out, "_counts.txt", False, False).data is None


def test_kde_cluster_strand_filter(out):
    counts_file(out, "T", [10, 20, 10, 20], strands=["forward", "reverse", "forward", "reverse"])
    k = KDE_cluster(target_row("T"), out, "_counts.txt", False, False, curr_strand="forward")
    assert k.data.counts.tolist() == [10.0, 10.0]


def test_kde_get_stats_adds_freq_and_outlier_columns(out):
    counts_file(out, "T", OUT)
    k = KDE_cluster(target_row("T"), out, "_counts.txt", False, False)
    d = k.get_stats(False, filter_outliers=True, filter_quantile=0.25)
    assert d.loc[d.counts == 10.0, "freq"].iloc[0] == 10
    assert d.loc[d.counts == 30.0, "freq"].iloc[0] == 1
    assert d.outlier.sum() == 1 and bool(d.loc[d.counts == 30.0, "outlier"].iloc[0])
    assert not d.flanking_outlier.any()


def test_kde_get_stats_without_filter_has_no_outliers(out):
    counts_file(out, "T", OUT)
    d = KDE_cluster(target_row("T"), out, "_counts.txt", False, False).get_stats(False)
    assert not d.outlier.any()


# ------------------------------------------------------------------ GMMStats
def test_gmmstats_init_trims_flanks():
    g = GMMStats(pd.Series(["T", "a" * 50, "ccc ", "t" * 50]))
    assert g.name == "T" and g.prefix == "A" * 30 and g.repeat == "CCC" and g.suffix == "T" * 30


def test_gmm_get_stats_columns_and_freq(out):
    counts_file(out, "T", UNI)
    p = out + "_T_counts.txt"
    d = GMMStats(target_row("T")).get_stats(p, out, False)
    assert list(d.columns[-4:]) == ["counts", "freq", "outlier", "flanking_outlier"]
    assert d.loc[d.counts == 20.0, "freq"].iloc[0] == 8


def test_gmm_get_stats_strand_filter(out):
    counts_file(out, "T", [10, 20, 10, 20], strands=["forward", "reverse", "forward", "reverse"])
    d = GMMStats(target_row("T")).get_stats(out + "_T_counts.txt", out, False, curr_strand="reverse")
    assert d.counts.tolist() == [20.0, 20.0]


def test_gmm_call_peaks_single_peak_stats_match_numpy(out):
    counts_file(out, "T", UNI)
    g = GMMStats(target_row("T"))
    d = g.get_stats(out + "_T_counts.txt", out, False)
    row, assign = g.call_peaks(d, out, 1, plot=False, save_allele_plots=False)
    c = np.array(UNI, dtype=float)
    assert row["A1:median"] == np.median(c)
    assert row["A1:mode"] == 20.0
    assert row["A1:SD"] == pytest.approx(c.std(ddof=1))
    assert row["A1:supporting_reads"] == len(c)
    assert row["num_supporting_reads"] == len(c)
    assert set(np.asarray(assign)) == {0}


def test_gmm_call_peaks_one_read_and_no_reads(out):
    g = GMMStats(target_row("T"))
    one = pd.DataFrame({"counts": [17.0]})
    row, assign = g.call_peaks(one, out, 2, plot=False, save_allele_plots=False)
    assert row["A1:median"] == 17.0 and row["A1:SD"] == 0 and row["A1:supporting_reads"] == 1
    assert row["A2:median"] == 0 and row["num_supporting_reads"] == 1
    assert list(assign) == [0]
    row, assign = g.call_peaks(pd.DataFrame({"counts": []}), out, 2, plot=False, save_allele_plots=False)
    assert row["A1:supporting_reads"] == 0 and row["num_supporting_reads"] == 0
    assert list(assign) == [-1]


def test_gmm_call_peaks_two_separated_modes(out):
    counts_file(out, "T", BI)
    g = GMMStats(target_row("T"))
    d = g.get_stats(out + "_T_counts.txt", out, False)
    row, assign = g.call_peaks(d, out, 2, plot=False, save_allele_plots=False)
    meds = sorted([row["A1:median"], row["A2:median"]])
    assert meds == [10.0, 30.0]
    assert sorted([row["A1:supporting_reads"], row["A2:supporting_reads"]]) == [17, 20]
    assert row["num_supporting_reads"] == 37
    assert len(assign) == 37 and set(np.asarray(assign)) == {0, 1}


# ------------------------------------------------------------------ call_peaks (the wrapper used by main)
def call(out, name, method, max_peaks, **kw):
    return call_peaks(target_row(name, method), out, "_counts.txt", False, max_peaks, **kw)


def assignments(out):
    cols = ["name", "read_id", "strand", "align_score", "neg_log_likelihood", "subset_likelihood", "repeat_likelihood",
            "repeat_start", "repeat_end", "align_start", "align_end", "counts", "freq", "cluster_assignments", "outlier",
            "peak_calling_method"]
    return pd.read_csv(out + "_read_assignments.tsv", sep="\t", header=None, names=cols)


def test_call_peaks_kde_single_peak(out):
    counts_file(out, "T", UNI)
    r = call(out, "T", "kde", 1)
    c = np.array(UNI, dtype=float)
    assert r["A1:median"] == 20.0 and r["A1:mode"] == 20
    assert r["A1:SD"] == pytest.approx(c.std())  # KDE reports the population SD
    assert r["A1:supporting_reads"] == 21 == r["num_supporting_reads"]
    assert r["peak_calling_method"] == "kde" and r["bandwidth"] > 0
    a = assignments(out)
    assert len(a) == 21 and set(a.cluster_assignments) == {1} and not a.outlier.any()
    assert set(a.peak_calling_method) == {"kde"} and set(a.name) == {"T"}


def test_call_peaks_kde_two_peaks_separated_modes(out):
    counts_file(out, "T", BI)
    r = call(out, "T", "kde", 2)
    assert (r["A1:median"], r["A2:median"]) == (10.0, 30.0)
    assert (r["A1:mode"], r["A2:mode"]) == (10, 30)
    assert (r["A1:supporting_reads"], r["A2:supporting_reads"]) == (20, 17)
    assert r["num_supporting_reads"] == 37
    a = assignments(out)
    assert dict(a.groupby("counts").cluster_assignments.first()) == {9.0: 1, 10.0: 1, 11.0: 1, 29.0: 2, 30.0: 2, 31.0: 2}


def test_call_peaks_kde_more_peaks_than_data_clusters_pads_with_zeros(out):
    counts_file(out, "T", UNI)
    r = call(out, "T", "kde", 2)
    assert r["A1:supporting_reads"] == 21
    assert (r["A2:median"], r["A2:mode"], r["A2:SD"], r["A2:supporting_reads"]) == (0, 0, 0, 0)


def test_call_peaks_kde_throw_outliers_removes_outlier_from_call(out):
    counts_file(out, "T", OUT)
    r = call(out, "T", "kde_throw_outliers", 1)
    assert r["A1:supporting_reads"] == 26 and r["num_supporting_reads"] == 26
    assert r["A1:median"] == 11.0
    a = assignments(out)
    assert a.outlier.sum() == 1 and bool(a.loc[a.counts == 30.0, "outlier"].iloc[0])


def test_call_peaks_kde_without_data_returns_null_row(out):
    counts_file(out, "T", [0, 0, 0])
    r = call(out, "T", "kde", 2)
    assert r["name"] == "T" and r["num_supporting_reads"] == 0
    assert r["bandwidth"] == -1 and r["peak_calling_method"] == -1
    assert r["A1:median"] == 0 and r["A2:supporting_reads"] == 0
    assert not os.path.exists(out + "_read_assignments.tsv")


def test_call_peaks_kde_missing_file_returns_null_row(out):
    r = call(out, "nofile", "kde", 1)
    assert r["num_supporting_reads"] == 0 and r["A1:median"] == 0


def test_call_peaks_gmm_single_peak(out):
    counts_file(out, "T", UNI)
    r = call(out, "T", "gmm", 1)
    assert r["A1:median"] == 20.0 and r["A1:mode"] == 20.0
    assert r["A1:SD"] == pytest.approx(np.array(UNI, dtype=float).std(ddof=1))
    assert r["A1:supporting_reads"] == 21 == r["num_supporting_reads"]
    assert r["bandwidth"] == -1 and r["peak_calling_method"] == "gmm"
    a = assignments(out)
    assert len(a) == 21 and set(a.cluster_assignments) == {1}  # GMM clusters are 1-based in the output


def test_call_peaks_gmm_two_separated_modes(out):
    counts_file(out, "T", BI)
    r = call(out, "T", "gmm", 2)
    assert sorted([r["A1:median"], r["A2:median"]]) == [10.0, 30.0]
    assert sorted([r["A1:supporting_reads"], r["A2:supporting_reads"]]) == [17, 20]
    assert r["num_supporting_reads"] == 37
    assert set(assignments(out).cluster_assignments) == {1, 2}


def test_call_peaks_gmm_missing_file_returns_null_row(out, capsys):
    r = call(out, "nofile", "gmm", 2)
    assert "writing null row" in capsys.readouterr().out
    assert r["name"] == "nofile" and r["num_supporting_reads"] == 0
    assert r["A2:median"] == 0 and r["bandwidth"] == -1 and r["peak_calling_method"] == -1


def test_call_peaks_gmm_filter_outliers_marks_outliers(out):
    counts_file(out, "T", OUT)
    r = call(out, "T", "gmm", 1, filter_outliers=True)
    assert r["num_supporting_reads"] == 26
    a = assignments(out)
    assert a.outlier.sum() == 1 and bool(a.loc[a.counts == 30.0, "outlier"].iloc[0])


def test_call_peaks_flanking_like_filter_flags_low_likelihood_reads(out):
    counts_file(out, "T", UNI)
    # make the last read's flanking likelihood (subset - repeat) far below the rest
    p = "%s_T_counts.txt" % out
    lines = open(p).read().strip().split("\n")
    f = lines[-1].split(" ")
    f[4] = "-5000.0"
    lines[-1] = " ".join(f)
    open(p, "w").write("\n".join(lines) + "\n")
    r = call(out, "T", "gmm", 1, flanking_like_filter=True)
    assert r["num_supporting_reads"] == 20
    a = pd.read_csv(out + "_read_assignments.tsv", sep="\t", header=None)
    assert len(a.columns) == 17  # the flanking_outlier column is added
    assert a.iloc[:, 15].sum() == 1


def test_call_peaks_writes_plots_when_asked(out, tmp_path):
    counts_file(out, "T", BI)
    os.makedirs(out + "_plots")
    call_peaks(target_row("T", "kde"), out, "_counts.txt", True, 2)
    assert [f for f in os.listdir(out + "_plots") if f.endswith(".pdf")]


def test_call_peaks_kde_bootstrap_adds_ci_column(out):
    counts_file(out, "T", BI)
    r = call(out, "T", "kde", 2, bootstrap=True, resample_size=10)
    assert "A1:median_CI" in r.index
    lo, hi = r["A1:median_CI"]
    assert lo <= hi
