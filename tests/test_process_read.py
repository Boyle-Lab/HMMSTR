"""Tests for Process_Read (mappy alignment of prefix/suffix, target assignment, subsetting) on tiny reads.

Reads are built as random 'junk' + prefix + repeat + suffix + random 'junk' from the shipped
AAAAG target (200 bp flanks), so alignment coordinates are known by construction.
"""
import pandas as pd
import pytest

from conftest import ALPHABET, rand_dna
from HMMSTR.HMMSTR import build_all, convert_to_fasta
from HMMSTR_utils.HMMSTR_utils import rev_comp
from process_read.process_read import Process_Read


@pytest.fixture()
def fa_out(tmp_path, aaaag_targets):
    out = str(tmp_path / "o")
    convert_to_fasta(aaaag_targets, out)
    return out


@pytest.fixture(scope="module")
def target(aaaag_targets):
    return aaaag_targets.iloc[0]


def make_read(target, left, right, n=12):
    return rand_dna(left, 5) + target.prefix + "AAAAG" * n + target.suffix + rand_dna(right, 6)


def test_convert_to_fasta_writes_prefix_and_suffix_files(fa_out, aaaag_targets):
    r = aaaag_targets.iloc[0]
    assert open(fa_out + "_prefix.fa").read() == ">AAAAG\n%s\n" % r.prefix
    assert open(fa_out + "_suffix.fa").read() == ">AAAAG\n%s\n" % r.suffix


def test_init_reports_missing_fasta_files(tmp_path, capsys):
    p = Process_Read("r", "ACGT", out=str(tmp_path / "none"))
    assert "Prefix fasta file does not exist" in capsys.readouterr().out
    assert p.read_id == "r" and p.cutoff == 30 and p.mode == "map-ont" and p.use_full_seq is False


def test_init_finds_existing_fasta_files(fa_out):
    p = Process_Read("r", "ACGT", out=fa_out)
    assert p.prefix_fa == fa_out + "_prefix.fa" and p.suffix_fa == fa_out + "_suffix.fa"


def test_align_mappy_forward_read(fa_out, target):
    p = Process_Read("r", make_read(target, 300, 300), out=fa_out)
    p.align_mappy()
    pre, suf = p.prefix_df, p.suffix_df
    assert len(pre) == 1 and len(suf) == 1
    r = pre.iloc[0]
    assert (r["name"], r.prefix_start, r.prefix_end, r.strand, r.alignment_length) == ("AAAAG", 300, 500, 1, 200)
    assert r.prefix_mapq >= 30
    s = suf.iloc[0]
    # repeat is 12 * 5 = 60 bp, so the suffix starts at 560
    assert (s["name"], s.suffix_start, s.suffix_end, s.strand, s.alignment_length) == ("AAAAG", 560, 760, 1, 200)


def test_align_mappy_reverse_read(fa_out, target):
    p = Process_Read("r", rev_comp(make_read(target, 300, 300)), out=fa_out)
    p.align_mappy()
    r, s = p.prefix_df.iloc[0], p.suffix_df.iloc[0]
    # reverse complement flips the order: suffix first (300..500), then prefix (560..760)
    assert (r.strand, r.prefix_start, r.prefix_end) == (-1, 560, 760)
    assert (s.strand, s.suffix_start, s.suffix_end) == (-1, 300, 500)


def test_align_mappy_no_hit_sets_false(fa_out):
    p = Process_Read("r", rand_dna(900, 77), out=fa_out)
    p.align_mappy()
    assert p.prefix_df is False and p.suffix_df is False


def test_align_mappy_cutoff_above_max_mapq_rejects_everything(fa_out, target):
    p = Process_Read("r", make_read(target, 300, 300), cutoff=61, out=fa_out)
    p.align_mappy()
    assert p.prefix_df is False and p.suffix_df is False


def test_align_mappy_target_filter(fa_out, target):
    p = Process_Read("r", make_read(target, 300, 300), out=fa_out)
    p.align_mappy(target="other")
    assert p.prefix_df is False and p.suffix_df is False
    p.align_mappy(target="AAAAG")
    assert len(p.prefix_df) == 1


@pytest.mark.parametrize("kw", [dict(k=15), dict(w=5), dict(k=15, w=5)])
def test_align_mappy_k_and_w_parameters(fa_out, target, kw):
    p = Process_Read("r", make_read(target, 300, 300), out=fa_out, **kw)
    p.align_mappy()
    assert (p.prefix_df.iloc[0].prefix_start, p.suffix_df.iloc[0].suffix_end) == (300, 760)


def test_align_mappy_best_n_one_gives_single_row_per_target(fa_out, target):
    p = Process_Read("r", make_read(target, 50, 50), out=fa_out)
    p.align_mappy()
    assert p.prefix_df.shape[0] == 1 and p.suffix_df.shape[0] == 1


# ------------------------------------------------------------------ assign_targets / get_align_info
def aligned(fa_out, seq, **kw):
    p = Process_Read("r", seq, out=fa_out, **kw)
    p.align_mappy()
    return p


@pytest.mark.parametrize(
    "left,right,start,end",
    [
        (300, 300, 100, 959),  # both windows are +-400 around the flanks
        (100, 300, 250, 759),  # starts close to the read start: window starts 50 bp inside the prefix
        (300, 100, 100, 609),  # ends close to the read end: window ends 50 bp inside the suffix
        (100, 100, 250, 409),  # both
    ],
)
def test_assign_targets_forward_subset_windows(fa_out, aaaag_targets, target, left, right, start, end):
    seq = make_read(target, left, right)
    p = aligned(fa_out, seq)
    p.assign_targets(aaaag_targets)
    info = p.target_info["AAAAG"]
    assert info["strand"] == "forward"
    assert (info["subset_start"], info["subset_end"]) == (start, end)
    assert info["subset"] == seq[start : end + 1]
    assert (info["align_start"], info["align_end"]) == (left, left + 460)
    assert info["repeat"] == "AAAAG" and info["prefix"] == target.prefix and info["suffix"] == target.suffix
    assert (info["prefix_align_length"], info["suffix_align_length"]) == (200, 200)
    assert info["prefix_mapq"] >= 30 and info["suffix_mapq"] >= 30


def test_assign_targets_reverse_read(fa_out, aaaag_targets, target):
    seq = rev_comp(make_read(target, 300, 300))
    p = aligned(fa_out, seq)
    p.assign_targets(aaaag_targets)
    info = p.target_info["AAAAG"]
    assert info["strand"] == "reverse"
    assert (info["align_start"], info["align_end"]) == (300, 760)
    assert (info["subset_start"], info["subset_end"]) == (100, 959)
    assert info["subset"] == seq[100:960]


def test_assign_targets_use_full_seq(fa_out, aaaag_targets, target):
    seq = make_read(target, 300, 300)
    p = aligned(fa_out, seq, use_full_seq=True)
    p.assign_targets(aaaag_targets)
    info = p.target_info["AAAAG"]
    assert info["subset"] == seq
    assert (info["subset_start"], info["subset_end"]) == (0, len(seq) - 1)


def test_assign_targets_no_alignment(fa_out, aaaag_targets):
    p = aligned(fa_out, rand_dna(900, 77))
    assert p.assign_targets(aaaag_targets) is False
    assert p.target_info == {}


def test_assign_targets_incompatible_orientation_is_dropped(fa_out, aaaag_targets, target):
    # prefix on the forward strand, suffix reverse-complemented: alignments on different strands
    seq = rand_dna(300, 5) + target.prefix + "AAAAG" * 12 + rev_comp(target.suffix) + rand_dna(300, 6)
    p = aligned(fa_out, seq)
    p.assign_targets(aaaag_targets)
    assert p.target_info == {}


def test_assign_targets_only_targets_present_in_read(tmp_path, aaaag_targets, target):
    other = pd.DataFrame({"name": ["OTHER"], "prefix": [rand_dna(200, 31)], "repeat": ["CAG"], "suffix": [rand_dna(200, 32)]})
    both = pd.concat([aaaag_targets, other], ignore_index=True)
    out = str(tmp_path / "o")
    convert_to_fasta(both, out)
    p = Process_Read("r", make_read(target, 300, 300), out=out)
    p.align_mappy()
    p.assign_targets(both)
    assert list(p.target_info) == ["AAAAG"]
    # and a read from the other target is assigned to the other target only
    oseq = rand_dna(300, 8) + other.prefix[0] + "CAG" * 15 + other.suffix[0] + rand_dna(300, 9)
    q = Process_Read("q", oseq, out=out)
    q.align_mappy()
    q.assign_targets(both)
    assert list(q.target_info) == ["OTHER"]
    assert q.target_info["OTHER"]["repeat"] == "CAG"


def test_keep_region_logic(fa_out):
    p = Process_Read("r", "ACGT", out=fa_out)
    empty = pd.DataFrame({"strand": []})
    s_fwd, s_rev = pd.DataFrame({"strand": [1]}), pd.DataFrame({"strand": [-1]})
    assert p.keep_region(s_fwd, s_fwd) is True
    assert p.keep_region(s_rev, s_rev) is True
    assert p.keep_region(s_fwd, s_rev) is False
    assert p.keep_region(empty, s_fwd) is False
    assert p.keep_region(s_fwd, empty) is False
