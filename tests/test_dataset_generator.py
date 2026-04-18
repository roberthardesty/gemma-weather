"""Shape tests for ``training.generate_dataset``.

These do not exercise transformers — ``build_tools()`` is mocked out so the
test suite keeps running CPU-only. They verify that the generator emits
the schema the TRL trainer expects and that day/hour phrase resolution is
internally consistent.
"""
from __future__ import annotations

from datetime import date
from unittest.mock import patch

import pytest

from training import generate_dataset as gd


@pytest.fixture
def fake_tools() -> list[dict]:
    """Minimal stand-in for ``build_tools()`` so this test never pulls in
    transformers."""
    return [
        {
            "type": "function",
            "function": {
                "name": "get_current_conditions",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]


def test_next_weekday_offset_is_in_1_to_7():
    today = date(2026, 4, 17)  # Friday
    # Same-weekday → 7 (means "next Friday"), not 0.
    assert gd._next_weekday_offset(today, 4) == 7
    # Saturday from Friday → 1.
    assert gd._next_weekday_offset(today, 5) == 1
    # Thursday from Friday → 6.
    assert gd._next_weekday_offset(today, 3) == 6


def test_day_phrases_offsets_always_in_getter_range():
    for d_off in range(0, 365, 13):  # sample across the year
        today = date(2026, 1, 1).fromordinal(date(2026, 1, 1).toordinal() + d_off)
        for phrase, off in gd._day_phrases_for(today):
            assert 0 <= off <= 6, f"phrase {phrase!r} → offset {off} out of range"


def test_day_phrase_weekday_resolution_is_correct():
    # 2026-04-17 is a Friday.
    today = date(2026, 4, 17)
    phrases = dict(gd._day_phrases_for(today))
    # "Monday" should be 3 days away from Friday.
    assert phrases["Monday"] == 3
    assert phrases["on Monday"] == 3
    assert phrases["next Monday"] == 3
    # "Saturday" is tomorrow.
    assert phrases["Saturday"] == 1
    # "This weekend" points at that same Saturday.
    assert phrases["this weekend"] == 1


def test_generate_dry_run_shape(fake_tools):
    with patch.object(gd, "build_tools", return_value=fake_tools):
        train, eval_ = gd.generate(n_train=0, n_eval=0, seed=0, dry_run=True)
    # dry_run forces 30/10.
    assert len(train) == 30
    assert len(eval_) == 10

    for row in train + eval_:
        assert set(row.keys()) == {"messages", "tools"}
        assert row["tools"] == fake_tools
        msgs = row["messages"]
        assert len(msgs) == 3
        assert msgs[0] == {"role": "developer", "content": gd.TRIGGER}
        assert msgs[1]["role"] == "user"
        assert msgs[1]["content"].startswith("Today is ")
        assert msgs[2]["role"] == "assistant"
        calls = msgs[2]["tool_calls"]
        assert len(calls) == 1
        fn = calls[0]["function"]
        assert fn["name"] in (
            "get_current_conditions",
            "get_detailed_summary",
            "get_hourly_forecast",
            "unsupported",
        )
        assert isinstance(fn["arguments"], dict)


def test_generate_is_deterministic(fake_tools):
    with patch.object(gd, "build_tools", return_value=fake_tools):
        a_train, a_eval = gd.generate(n_train=20, n_eval=5, seed=42)
        b_train, b_eval = gd.generate(n_train=20, n_eval=5, seed=42)
    assert a_train == b_train
    assert a_eval == b_eval


def test_generate_covers_all_three_getters_plus_unsupported(fake_tools):
    with patch.object(gd, "build_tools", return_value=fake_tools):
        train, _ = gd.generate(n_train=500, n_eval=0, seed=0)
    names = {row["messages"][2]["tool_calls"][0]["function"]["name"] for row in train}
    assert "get_current_conditions" in names
    assert "get_detailed_summary" in names
    assert "get_hourly_forecast" in names
    assert "unsupported" in names


def test_daily_args_stay_in_range(fake_tools):
    with patch.object(gd, "build_tools", return_value=fake_tools):
        train, _ = gd.generate(n_train=1000, n_eval=0, seed=1)
    for row in train:
        fn = row["messages"][2]["tool_calls"][0]["function"]
        if fn["name"] == "get_detailed_summary":
            off = fn["arguments"]["day_offset"]
            assert 0 <= off <= 6
        elif fn["name"] == "get_hourly_forecast":
            off = fn["arguments"]["hour_offset"]
            assert 0 <= off <= 167
