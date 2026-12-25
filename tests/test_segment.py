import random

from ragshield import Doc, segment


def seg(text, doc_id="d"):
    return segment(Doc(doc_id, text))


def check_invariants(text, spans):
    assert "".join(s.text for s in spans) == text  # exact string-level coverage
    pos = 0
    for i, s in enumerate(spans):
        assert s.index == i
        assert s.start == pos and s.end > s.start
        assert text[s.start : s.end] == s.text
        pos = s.end
    assert pos == len(text)


def kinds(spans):
    return [s.kind for s in spans]


def texts(spans):
    return [s.text for s in spans]


# ---------- empty / whitespace ----------
def test_empty_document():
    assert seg("") == []


def test_whitespace_only_single_blank_span():
    for t in [" ", "\n", "\n\n  \t\n", "\u3000", "\r\n"]:
        sp = seg(t)
        check_invariants(t, sp)
        assert kinds(sp) == ["blank"] and sp[0].text == t


def test_leading_blank_lines_merge_forward_trailing_merge_back():
    t = "\n\n  \nHello there.\n\n\n"
    sp = seg(t)
    check_invariants(t, sp)
    assert texts(sp) == [t]


def test_blank_line_between_paragraphs_attaches_to_previous():
    t = "A one.\n\nB two."
    sp = seg(t)
    check_invariants(t, sp)
    assert texts(sp) == ["A one.\n\n", "B two."]


def test_line_ending_styles_and_tabs():
    for nl in ["\n", "\r\n", "\r"]:
        t = f"First line.{nl}\tSecond line.{nl}"
        sp = seg(t)
        check_invariants(t, sp)
        # whitespace after a terminator, incl. next-line indentation, stays with the previous span
        assert texts(sp) == [f"First line.{nl}\t", f"Second line.{nl}"]


def test_no_trailing_newline():
    t = "No newline at end"
    sp = seg(t)
    check_invariants(t, sp)
    assert texts(sp) == [t]


# ---------- sentences ----------
def test_basic_sentences_keep_trailing_space():
    t = "Hello world. This is a test! Really? Yes."
    sp = seg(t)
    check_invariants(t, sp)
    assert texts(sp) == ["Hello world. ", "This is a test! ", "Really? ", "Yes."]
    assert set(kinds(sp)) == {"sentence"}


def test_abbreviations_decimals_initials_do_not_split():
    t = "Dr. Smith arrived at 3.14 p.m. today. He left. J. K. Rowling wrote it."
    sp = seg(t)
    check_invariants(t, sp)
    assert texts(sp) == [
        "Dr. Smith arrived at 3.14 p.m. today. ",
        "He left. ",
        "J. K. Rowling wrote it.",
    ]


def test_closing_quotes_and_brackets():
    t = 'He said "stop." Then (really) left.'
    sp = seg(t)
    check_invariants(t, sp)
    assert texts(sp) == ['He said "stop." ', "Then (really) left."]


def test_cjk_terminators():
    t = "这是第一句。这是第二句！第三句？"
    sp = seg(t)
    check_invariants(t, sp)
    assert texts(sp) == ["这是第一句。", "这是第二句！", "第三句？"]


def test_hard_wrapped_sentence_spans_lines():
    t = "This is one\nsentence. Next one."
    sp = seg(t)
    check_invariants(t, sp)
    assert texts(sp) == ["This is one\nsentence. ", "Next one."]


# ---------- bullets ----------
def test_bullet_list_one_span_per_item():
    t = "- a\n* b\n+ c\n1. d\n2) e\n• f\na) g\n"
    sp = seg(t)
    check_invariants(t, sp)
    assert kinds(sp) == ["bullet"] * 7
    assert texts(sp) == ["- a\n", "* b\n", "+ c\n", "1. d\n", "2) e\n", "• f\n", "a) g\n"]


def test_bullet_item_with_multiple_sentences_is_one_span():
    t = "- Do X. Then do Y.\n- Z.\n"
    sp = seg(t)
    check_invariants(t, sp)
    assert texts(sp) == ["- Do X. Then do Y.\n", "- Z.\n"]


def test_nested_indented_bullets():
    t = "- a\n  - b\n    * c\n"
    sp = seg(t)
    check_invariants(t, sp)
    assert kinds(sp) == ["bullet"] * 3


def test_not_a_bullet():
    for t in ["-5 degrees today.", "2024. was a year.", "-", "* ", "a.b is fine."]:
        sp = seg(t)
        check_invariants(t, sp)
        assert "bullet" not in kinds(sp), t


def test_prose_bullets_prose_mix():
    t = "Intro sentence.\n- a\n- b\nOutro."
    sp = seg(t)
    check_invariants(t, sp)
    assert kinds(sp) == ["sentence", "bullet", "bullet", "sentence"]
    assert texts(sp)[-1] == "Outro."


# ---------- code fences ----------
def test_code_fence_lines_are_own_spans():
    t = "Text.\n```python\nx = 1\nprint(x)\n```\nAfter."
    sp = seg(t)
    check_invariants(t, sp)
    assert kinds(sp) == ["sentence"] + ["code"] * 4 + ["sentence"]
    assert texts(sp)[1] == "```python\n" and texts(sp)[-1] == "After."


def test_bullet_and_sentences_inside_fence_stay_code():
    t = "```\n- not a bullet. Nor this one.\n\n```\n"
    sp = seg(t)
    check_invariants(t, sp)
    assert set(kinds(sp)) == {"code"}


def test_unterminated_fence_runs_to_end():
    t = "Before.\n```\nline1\nline2"
    sp = seg(t)
    check_invariants(t, sp)
    assert kinds(sp) == ["sentence", "code", "code", "code"]


def test_tilde_fence_and_mismatched_closer():
    t = "~~~\n```\nstill code\n~~~\nDone."
    sp = seg(t)
    check_invariants(t, sp)
    assert kinds(sp) == ["code"] * 4 + ["sentence"]


def test_longer_fence_needs_longer_closer():
    t = "````\n```\ninner\n````\nEnd."
    sp = seg(t)
    check_invariants(t, sp)
    assert kinds(sp) == ["code"] * 4 + ["sentence"]


def test_indented_fence_and_crlf():
    t = "Intro.\r\n  ```\r\n  code\r\n  ```\r\nOut."
    sp = seg(t)
    check_invariants(t, sp)
    assert kinds(sp) == ["sentence", "code", "code", "code", "sentence"]


# ---------- metadata & raw-text behaviour ----------
def test_doc_id_and_indices():
    sp = seg("One. Two.", doc_id="doc-7")
    assert [s.doc_id for s in sp] == ["doc-7", "doc-7"]
    assert [s.index for s in sp] == [0, 1]


def test_segmentation_is_on_raw_text_with_invisible_chars():
    t = "Hello\u200b. World\u200d."
    sp = seg(t)
    check_invariants(t, sp)
    assert texts(sp) == ["Hello\u200b. ", "World\u200d."]


def test_deterministic():
    t = "A. B.\n- c\n```\nd\n```\n"
    assert seg(t) == seg(t)


# ---------- randomized coverage ----------
TOKENS = [
    "Hello", " ", "  ", "\t", "\n", "\r\n", "\r", ".", "! ", "? ", "。", "…", "\u200b",
    "- ", "* ", "1. ", "a) ", "```", "~~~", "```py\n", "Dr.", "3.14", '"', ")", "中", "\u3000",
    "\u2028", "x",
]


def test_randomized_exact_coverage():
    rng = random.Random(777)
    for _ in range(4000):
        t = "".join(rng.choice(TOKENS) for _ in range(rng.randint(0, 25)))
        sp = seg(t)
        check_invariants(t, sp)
        if t == "":
            assert sp == []
