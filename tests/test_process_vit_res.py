"""Tests for process_vit_res: label_states, calc_likelihood, count_repeats, print_labelled.

Every expected value below is worked out by hand from the small state lists / Viterbi
output texts constructed in each test (the docstrings show the arithmetic).
"""
import re

import pytest

from process_vit_res.process_vit_res import (
    calc_likelihood,
    count_repeats,
    label_states,
    print_labelled,
)


def make_vit_out(mle, path, ints, decs):
    """Text in the format printed by c_files.hmm.run_main (see test_viterbi_hmm for the real thing)."""
    return (
        "Viterbi  MLE log prob = %E\nOptimal state sequence:\nT= %d\n%s \n%s \n%s \n"
        % (mle, len(path), " ".join(map(str, path)), " ".join(map(str, ints)), " ".join(map(str, decs)))
    )


# Example 1: no insertions or deletions.
# states 1..8, path labels: G1 G1 PM1 PM2 RM1 RM2 SM1 SM2 G2 G2
STATES1 = ["G1", "PM1", "PM2", "RM1", "RM2", "SM1", "SM2", "G2"]
PATH1 = [1, 1, 2, 3, 4, 5, 6, 7, 8, 8]
# likelihood i = ints[i] + dec/1000 (decs are given the way the C code writes them, negative)
INTS1 = [-1, -2, -3, -4, -5, -6, -7, -8, -9, -10]
DECS1 = [0, -500, -250, 0, 0, -750, 0, 0, -100, 0]
# => L = [-1.0, -2.5, -3.25, -4, -5, -6.75, -7, -8, -9.1, -10]

# Example 2: deletions. states 1..9, path labels:
# idx: 0:G1 1:PM1 2:PD2 3:PM2 4:RM1 5:RD2 6:RM2 7:SM1 8:G2
STATES2 = ["G1", "PM1", "PD2", "PM2", "RM1", "RD2", "RM2", "SM1", "G2"]
PATH2 = [1, 2, 3, 4, 5, 6, 7, 8, 9]
INTS2 = [-1, -2, -3, -4, -5, -6, -7, -8, -9]
DECS2 = [0] * 9

# Example 3: insertions. idx: 0:G1 1:PM1 2:PI1 3:RM1 4:RI1 5:SM1 6:G2
STATES3 = ["G1", "PM1", "PI1", "RM1", "RI1", "SM1", "G2"]
PATH3 = [1, 2, 3, 4, 5, 6, 7]


def test_label_states_no_indels():
    vit = make_vit_out(-12.5, PATH1, INTS1, DECS1)
    labeled, pointers, mle = label_states(vit, STATES1)
    assert labeled == ["G1", "G1", "PM1", "PM2", "RM1", "RM2", "SM1", "SM2", "G2", "G2"]
    assert mle == pytest.approx(-12.5)
    # first index of each section; D / I lists are empty
    assert pointers == {"P": 2, "R": 4, "S": 6, "G2": 8, "D": [], "I": []}


def test_label_states_records_deletion_indices():
    labeled, pointers, _ = label_states(make_vit_out(-1.0, PATH2, INTS2, DECS2), STATES2)
    assert labeled == ["G1", "PM1", "PD2", "PM2", "RM1", "RD2", "RM2", "SM1", "G2"]
    assert pointers["D"] == [2, 5]
    assert pointers["I"] == []
    assert (pointers["P"], pointers["R"], pointers["S"], pointers["G2"]) == (1, 4, 7, 8)


def test_label_states_records_insertion_indices():
    labeled, pointers, _ = label_states(make_vit_out(-1.0, PATH3, [0] * 7, [0] * 7), STATES3)
    assert labeled == STATES3
    assert pointers["I"] == [2, 4]
    assert pointers["D"] == []
    assert (pointers["P"], pointers["R"], pointers["S"], pointers["G2"]) == (1, 3, 5, 6)


def test_label_states_unseen_sections_stay_false():
    # path that never leaves the first G state: no P/R/S/G2 pointer is set
    states = ["G1", "PM1", "RM1", "SM1", "G2"]
    _, pointers, _ = label_states(make_vit_out(-1.0, [1, 1, 1], [0, 0, 0], [0, 0, 0]), states)
    assert pointers["P"] is False and pointers["R"] is False and pointers["S"] is False and pointers["G2"] is False


def test_label_states_parses_scientific_notation_mle():
    vit = "Viterbi  MLE log prob = -1.234560E+03\nOptimal state sequence:\nT= 2\n1 2 \n0 0 \n0 0 \n"
    _, _, mle = label_states(vit, ["G1", "G2"])
    assert mle == pytest.approx(-1234.56)


def test_calc_likelihood_no_indels():
    vit = make_vit_out(-12.5, PATH1, INTS1, DECS1)
    labeled, pointers, _ = label_states(vit, STATES1)
    read = "ACGTACGTAC"
    final, labels, repeats, context, rep_like, rstart, rend = calc_likelihood(
        vit, pointers, labeled, STATES1, read, 100, 109
    )
    # L[G2-1=7] - L[P-1=1] = -8 - (-2.5)
    assert final == pytest.approx(-5.5)
    # L[S-1=5] - L[R-1=3] = -6.75 - (-4)
    assert rep_like == pytest.approx(-2.75)
    assert labels == "PM1-PM2-RM1-RM2-SM1-SM2"
    # context = bases at the non-G labelled positions 2..7 of the read
    assert context == "GTACGT"
    # repeat = context[R-P : S-P] = context[2:4]
    assert repeats == "AC"
    # no deletions: coordinates are pointer + subset_start
    assert (rstart, rend) == (4 + 100, 6 + 100)


def test_calc_likelihood_with_deletions():
    vit = make_vit_out(-1.0, PATH2, INTS2, DECS2)
    labeled, pointers, _ = label_states(vit, STATES2)
    read = "ACGTACGTA"
    final, labels, repeats, context, rep_like, rstart, rend = calc_likelihood(
        vit, pointers, labeled, STATES2, read, 50, 58
    )
    # L = -(i+1): L[7] - L[0] = -8 - (-1)
    assert final == pytest.approx(-7.0)
    # L[S-1=6] - L[R-1=3] = -7 - (-4)
    assert rep_like == pytest.approx(-3.0)
    assert labels == "PM1-PD2-PM2-RM1-RD2-RM2-SM1"
    # deletions become '-' and do not consume read bases: P M(C) D(-) M(G) R(T) D(-) R(A) S(C)
    assert context == "C-GT-AC"
    assert repeats == "T-A"  # context[R-P=3 : S-P=6]
    # one deletion before R (idx 2), two before S (idx 2 and 5)
    assert rstart == 4 + 50 - 1
    assert rend == 7 + 50 - 2


def test_calc_likelihood_combines_integer_and_decimal_parts():
    # likelihood = float("<int>.<abs(dec)>")
    vit = make_vit_out(-1.0, PATH1, INTS1, DECS1)
    labeled, pointers, _ = label_states(vit, STATES1)
    out = calc_likelihood(vit, pointers, labeled, STATES1, "A" * 10, 0, 9)
    assert out[0] == pytest.approx(-8.0 - (-2.5))


@pytest.mark.parametrize(
    "labeled,pointers,repeat_len,expected",
    [
        # R=3, S=5 -> region RM1,RI1 (2 states, 1 insertion) -> (2-1)/1
        (STATES3, {"R": 3, "S": 5}, 1, 1.0),
        # 10 repeat states, 2 insertions, unit 4 -> (10-2)/4
        (["G1"] + ["RM%d" % i for i in range(1, 9)] + ["RI1", "RI2"] + ["SM1"], {"R": 1, "S": 11}, 4, 2.0),
        # no insertions, deletions already count as states: 9 states / 3
        (["G1"] + ["RM1", "RD2", "RM3"] * 3 + ["SM1"], {"R": 1, "S": 10}, 3, 3.0),
        # empty repeat region
        (["G1", "SM1"], {"R": 1, "S": 1}, 5, 0.0),
    ],
)
def test_count_repeats(labeled, pointers, repeat_len, expected):
    assert count_repeats(labeled, pointers, repeat_len, "ACGT") == pytest.approx(expected)


def test_count_repeats_returns_fractional_copy_number():
    labeled = ["G1"] + ["RM%d" % i for i in range(1, 8)] + ["SM1"]  # 7 repeat states, unit 5
    assert count_repeats(labeled, {"R": 1, "S": 8}, 5, "") == pytest.approx(1.4)


ANSI = re.compile(r"\x1b\[[0-9;]*m")


def test_print_labelled_writes_line_with_deletions_as_spaces(tmp_path):
    vit = make_vit_out(-1.0, PATH2, INTS2, DECS2)
    labeled, pointers, _ = label_states(vit, STATES2)
    _, labels, _, context, _, _, _ = calc_likelihood(vit, pointers, labeled, STATES2, "ACGTACGTA", 0, 8)
    out = tmp_path / "ctx.txt"
    print_labelled("read1", "forward", labels, context, pointers, str(out))
    print_labelled("read2", "reverse", labels, context, pointers, str(out))
    lines = out.read_text().split("\n")
    assert lines[-1] == ""  # file ends with a newline, appended twice
    assert len(lines) == 3
    # colour codes stripped: header, then the context with the deleted positions (idx 1 and 4 of context) blanked
    assert ANSI.sub("", lines[0]) == "read1 forward C GT AC"
    assert ANSI.sub("", lines[1]) == "read2 reverse C GT AC"
    assert "\x1b[" in lines[0]  # it is colour coded


def test_print_labelled_marks_insertions_with_green_background(tmp_path):
    vit = make_vit_out(-1.0, PATH3, [0] * 7, [0] * 7)
    labeled, pointers, _ = label_states(vit, STATES3)
    read = "ACGTAC"
    _, labels, _, context, _, _, _ = calc_likelihood(vit, pointers, labeled, STATES3, read, 0, 5)
    out = tmp_path / "ctx.txt"
    print_labelled("r", "forward", labels, context, pointers, str(out))
    line = out.read_text().rstrip("\n")
    assert ANSI.sub("", line) == "r forward " + context
    assert line.count("\x1b[5;37;42m") == 2  # one green-background escape per insertion
