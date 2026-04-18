"""Tests for :func:`gemma_weather.model.parse_function_call`.

The parser must correctly decode FunctionGemma's on-wire call format,
including ``<escape>``-wrapped string arguments, bare literals, and empty
bodies.
"""
from __future__ import annotations

import pytest

from gemma_weather.model import parse_function_call


def test_parses_empty_args():
    out = parse_function_call(
        "<start_function_call>call:get_current_conditions{}<end_function_call>"
    )
    assert out == {"name": "get_current_conditions", "arguments": {}}


def test_parses_int_arg():
    out = parse_function_call(
        "<start_function_call>call:get_quick_summary{day_offset:1}<end_function_call>"
    )
    assert out == {"name": "get_quick_summary", "arguments": {"day_offset": 1}}


def test_parses_escaped_string_arg():
    out = parse_function_call(
        "<start_function_call>call:search{query:<escape>hello, world<escape>}<end_function_call>"
    )
    assert out == {"name": "search", "arguments": {"query": "hello, world"}}


def test_parses_mixed_int_and_string_args():
    # Google's own example mixes bare literals and escaped strings in the
    # response block (reference §8). Our parser must handle the same mix in
    # the call block.
    out = parse_function_call(
        "<start_function_call>call:describe{day_offset:2,location:<escape>San Francisco, CA<escape>}<end_function_call>"
    )
    assert out == {
        "name": "describe",
        "arguments": {"day_offset": 2, "location": "San Francisco, CA"},
    }


def test_parses_float_and_bool_literals():
    out = parse_function_call(
        "<start_function_call>call:foo{lat:37.77,debug:true,name:<escape>x<escape>}<end_function_call>"
    )
    assert out["arguments"] == {
        "lat": pytest.approx(37.77),
        "debug": True,
        "name": "x",
    }


def test_picks_first_call_if_multiple_present():
    raw = (
        "<start_function_call>call:a{x:1}<end_function_call>"
        "<start_function_call>call:b{y:2}<end_function_call>"
    )
    assert parse_function_call(raw) == {"name": "a", "arguments": {"x": 1}}


def test_missing_call_block_raises():
    with pytest.raises(ValueError, match="no <start_function_call>"):
        parse_function_call("just some prose, no call here")


def test_unterminated_escape_raises():
    # The outer call block closes cleanly ({…}<end_function_call>) but the
    # <escape> around the string value is never closed — the inner parser
    # must surface that as a distinct error rather than silently eating it.
    bad = (
        "<start_function_call>call:foo{q:<escape>oops}<end_function_call>"
    )
    with pytest.raises(ValueError, match="unterminated <escape>"):
        parse_function_call(bad)


def test_empty_key_raises():
    bad = (
        "<start_function_call>call:foo{:1}<end_function_call>"
    )
    with pytest.raises(ValueError, match="empty argument key"):
        parse_function_call(bad)


def test_missing_colon_raises():
    bad = (
        "<start_function_call>call:foo{badpair}<end_function_call>"
    )
    with pytest.raises(ValueError, match="expected ':'"):
        parse_function_call(bad)
