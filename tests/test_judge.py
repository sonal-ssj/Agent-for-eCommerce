"""Unit tests for eval/judge.py's score parsing.

No LLM call: `parse_score` is pure text-in, int-out, so it's tested directly
against hand-built judge-reply strings.
"""
import pytest

from eval.judge import parse_score


def test_parse_score_reads_a_bare_integer():
    assert parse_score("7") == 7


def test_parse_score_reads_two_digit_scores():
    assert parse_score("10") == 10


def test_parse_score_tolerates_leading_whitespace_or_newline():
    assert parse_score("  8\n") == 8


def test_parse_score_raises_on_a_non_conforming_reply_instead_of_misreading_it():
    """A judge that ignores "reply with ONLY the integer" and says "score: 7
    out of 10" must not be silently parsed. The old digit-concatenation
    implementation would have read this as "710", clamped to 10 -- a wrong
    answer that would never be visible as wrong. The fixed implementation
    must raise instead, since the reply doesn't start with a bare integer."""
    with pytest.raises(ValueError):
        parse_score("score: 7 out of 10")
