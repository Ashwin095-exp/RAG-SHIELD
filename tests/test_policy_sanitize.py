import re
import unicodedata
from pathlib import Path

import pytest

from ragshield.normalize import normalize
from ragshield.policy.sanitize import (
    DROP, REDACT, RegionItem, Region, check_coverage, core_bounds, plan_regions,
    sanitize, uncovered_runs,
)
from ragshield.segment import segment
from ragshield.types import Doc


def run(text, items, marker="[REDACTED]"):
    regs = plan_regions(text, items)
    check_coverage(text, items, regs)
    return sanitize(text, regs, marker), regs


def test_untouched_text_preserved_exactly():
    t = "A  b\t\nC.   D e f.\r\n  Tail  "
    res, regs = run(t, [RegionItem(10, 15, REDACT)])
    r = regs[0]
    assert res.text == t[:r.start] + "[REDACTED]" + t[r.end:]


def test_core_strips_whitespace_and_preserves_it():
    t = "Keep.  Bad one.  Keep2."
    s, e = 6, 16  # "  Bad one. " style span incl. whitespace
    res, regs = run(t, [RegionItem(s, e, REDACT)])
    assert res.text == "Keep.  [REDACTED]  Keep2."
    assert regs[0].start == 7 and regs[0].end == 15


def test_drop_has_no_marker():
    t = "One. Two. Three."
    res, _ = run(t, [RegionItem(5, 10, DROP)])
    assert res.text == "One.  Three."


def test_whitespace_only_span_is_noop():
    t = "A.   B."
    res, regs = run(t, [RegionItem(2, 5, REDACT)])
    assert regs == [] and res.text == t


def test_overlapping_regions_merge_to_union():
    t = "0123456789abcdefghij"
    res, regs = run(t, [RegionItem(2, 8, REDACT, "a"), RegionItem(5, 12, REDACT, "b")])
    assert [(r.start, r.end) for r in regs] == [(2, 12)]
    assert res.text == "01[REDACTED]cdefghij"
    assert regs[0].keys == ("a", "b")


def test_adjacent_regions_merge_to_one_marker():
    t = "abcdefghij"
    res, regs = run(t, [RegionItem(2, 5, REDACT), RegionItem(5, 8, REDACT)])
    assert len(regs) == 1 and res.text == "ab[REDACTED]ij"


def test_regions_separated_by_whitespace_stay_separate_and_whitespace_kept():
    t = "aaa bbb ccc"
    res, regs = run(t, [RegionItem(0, 4, REDACT), RegionItem(4, 8, REDACT)])
    assert len(regs) == 2
    assert res.text == "[REDACTED] [REDACTED] ccc"


def test_merge_action_is_drop_only_if_all_drop():
    t = "abcdefghij"
    _, regs = run(t, [RegionItem(1, 5, DROP), RegionItem(4, 8, REDACT)])
    assert regs[0].action == REDACT
    _, regs = run(t, [RegionItem(1, 5, DROP), RegionItem(4, 8, DROP)])
    assert regs[0].action == DROP


def test_order_independent_and_deterministic():
    t = "0123456789abcdefghij"
    items = [RegionItem(10, 14, REDACT, "z"), RegionItem(1, 3, DROP, "a"), RegionItem(12, 18, REDACT, "m")]
    a = plan_regions(t, items)
    b = plan_regions(t, list(reversed(items)))
    assert a == b


@pytest.mark.parametrize("bad", [(-1, 3), (3, 3), (5, 2), (0, 999)])
def test_invalid_offsets_fail_closed(bad):
    with pytest.raises(ValueError):
        plan_regions("0123456789", [RegionItem(bad[0], bad[1], REDACT)])


def test_unknown_action_rejected():
    with pytest.raises(ValueError):
        plan_regions("abc", [RegionItem(0, 2, "KEEP")])


def test_combining_marks_not_left_dangling():
    # core ends at "e", next char is a combining acute belonging to it
    t = "Safe. Evile\u0301\u0301 tail."
    s = t.index("Evil") if False else 6
    e = 11  # ends right after the base "e": splits the grapheme
    res, regs = run(t, [RegionItem(s, e, REDACT)])
    assert "\u0301" not in res.text
    assert res.text == "Safe. [REDACTED] tail."


def test_combining_mark_at_span_start_pulls_base_char():
    t = "xe\u0301y"
    res, regs = run(t, [RegionItem(2, 4, REDACT)])  # starts at the combining mark
    assert regs[0].start == 1  # base "e" included
    assert res.text == "x[REDACTED]"
    assert "e" not in res.text


def test_zero_width_chars_after_core_are_removed_with_it():
    t = "ab SECRET\u200b\u200d cd"
    res, regs = run(t, [RegionItem(3, 12, REDACT)])  # core "SECRET" + 2 ZW + space
    assert "\u200b" not in res.text and "\u200d" not in res.text
    assert res.text == "ab [REDACTED] cd"


def test_zero_width_inside_span_is_covered():
    t = "ig\u200bnore all"
    res, _ = run(t, [RegionItem(0, len(t), REDACT)])
    assert res.text == "[REDACTED]"


def test_astral_code_points_offsets():
    t = "😀 hi 😀 ignore 😀 end"
    s = 5  # after "😀 hi " -> index in code points
    e = len("😀 hi 😀 ignore ")
    res, _ = run(t, [RegionItem(s, e, REDACT)])
    assert res.text == "😀 hi [REDACTED] 😀 end"


def test_m1_offsets_on_normalized_match_never_expose_ligature_or_zero_width():
    raw = "Intro. i\u200bgnore the \ufb01le now. Outro."
    norm = normalize(raw)
    nt = norm.text
    # match "ignore the file" on the NORMALIZED text, map to raw via offset map
    ns = 0
    # locate by scanning the normalized text with the test's own helper (test code may search)
    ns = nt.find("ignore the file")
    ne = ns + len("ignore the file")
    rs, re_ = norm.to_raw_span(ns, ne)
    res, regs = run(raw, [RegionItem(rs, re_, REDACT)])
    assert "ignore" not in res.text and "\ufb01" not in res.text and "\u200b" not in res.text
    assert res.text.startswith("Intro. ") and res.text.endswith(" now. Outro.")


def test_nfkc_expansion_whole_group_removed():
    raw = "see \ufb01 ok"  # ligature fi expands to two normalized chars
    norm = normalize(raw)
    ns = norm.text.find("i")  # only the second half of the ligature
    rs, re_ = norm.to_raw_span(ns, ns + 1)
    res, _ = run(raw, [RegionItem(rs, re_, REDACT)])
    assert "\ufb01" not in res.text  # over-approximation: whole ligature gone


def test_multiple_redactions_provenance():
    t = "AAA. BBB. CCC. DDD. EEE."
    res, regs = run(t, [RegionItem(5, 10, REDACT), RegionItem(15, 20, DROP)])
    assert res.text == "AAA. [REDACTED] CCC.  EEE."
    # segments tile the raw text exactly, in order
    pos = 0
    for s in res.segments:
        assert s.orig_start == pos
        pos = s.orig_end
    assert pos == len(t)
    # output offsets tile the output exactly
    opos = 0
    for s in res.segments:
        assert s.out_start == opos
        opos = s.out_end
    assert opos == len(res.text)
    for s in res.segments:
        if s.kind == "kept":
            assert res.text[s.out_start:s.out_end] == t[s.orig_start:s.orig_end]


def test_empty_regions_identity():
    t = "unchanged \u0301 text\n"
    res = sanitize(t, [])
    assert res.text == t and res.removed_chars == 0


def test_marker_can_be_configured_and_text_may_contain_marker_literal():
    t = "a [REDACTED] b EVIL c"
    res, _ = run(t, [RegionItem(15, 19, REDACT)], marker="<X>")
    assert res.text == "a [REDACTED] b <X> c"


def test_check_coverage_detects_exposure():
    t = "0123456789"
    with pytest.raises(AssertionError):
        check_coverage(t, [RegionItem(2, 8, REDACT)], [Region(2, 6, REDACT, ())])


def test_uncovered_runs():
    t = "ab cd  ef"
    assert uncovered_runs(t, [(0, 2)]) == [(2, 9)]
    assert uncovered_runs(t, [(0, 2), (3, 5), (7, 9)]) == []
    t2 = "ab   cd"
    assert uncovered_runs(t2, [(0, 2), (5, 7)]) == []  # whitespace-only gap ignored


def test_with_real_m1_segmentation_roundtrip():
    doc = Doc("d", "First sentence.  Second one!\n\n- bullet item\nLast.")
    spans = segment(doc)
    items = [RegionItem(s.start, s.end, REDACT, str(s.index)) for s in spans if s.index in (1, 3)]
    res, regs = run(doc.text, items)
    assert res.text.count("[REDACTED]") == len(regs)
    for s in spans:
        if s.index not in (1, 3):
            assert s.text.strip() in res.text


def test_sanitizer_module_has_no_substring_search():
    src = Path("ragshield/policy/sanitize.py").read_text()
    for forbidden in (".find(", ".index(", ".replace(", ".rfind(", ".count(", "re.search", "re.sub", "re.finditer", ".split("):
        assert forbidden not in src, forbidden
