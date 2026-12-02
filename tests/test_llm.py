import json

import numpy as np
import pytest

from zgame.board import board_to_rows
from zgame.llm import (
    FALLBACK_MODELS,
    THINKING_OFF,
    LLMRater,
    MockClient,
    RatingCache,
    estimate_cost,
    parse_reply,
    state_key,
    user_prompt,
)


def board_rows(text):
    return board_to_rows(np.array([[int(ch) for ch in row] for row in text.split("/")], dtype=np.uint8))


def test_prompt_and_key_describe_the_board():
    rows = board_rows("1110/1110/1100/0001")
    assert state_key(rows, 4, 4) == "4x4|1110/1110/1100/0001"
    prompt = user_prompt(rows, 4, 4)
    assert "1 1 1 0\n1 1 1 0\n1 1 0 0\n0 0 0 1" in prompt
    assert "Squares ON: 9" in prompt and "Forbidden pattern present: no" in prompt and "Current score: 9" in prompt
    bad = user_prompt(board_rows("111/111/111"), 3, 3)
    assert "Forbidden pattern present: yes" in bad and "Current score: 0" in bad


def test_parse_reply_validates_shape_and_clips():
    good = json.dumps({"ratings": [[0.1, 1.4], [-0.2, 0.5]], "stop": 2})
    ratings, stop = parse_reply(good, 2, 2)
    assert ratings.tolist() == [[0.1, 1.0], [0.0, 0.5]] and stop == 1.0
    assert parse_reply(good, 2, 3) is None
    assert parse_reply("not json", 2, 2) is None
    assert parse_reply(json.dumps({"ratings": [[1, 2], [3, None]], "stop": 0}), 2, 2) is None
    assert parse_reply(json.dumps({"ratings": [[1, 2], [3, 4]]}), 2, 2) is None


def test_rater_caches_and_never_asks_twice(tmp_path):
    client = MockClient()
    rater = LLMRater("claude-haiku-5-5", RatingCache("claude-haiku-5-5", tmp_path), client=client)
    states = [(board_rows("000/000/000"), 3, 3), (board_rows("110/110/000"), 3, 3), (board_rows("000/000/000"), 3, 3)]
    counts = rater.rate_many(states, workers=2)
    assert counts == {"requested": 2, "ok": 2, "fallback": 0, "failed": 0, "errors": 0} and len(client.calls) == 2
    assert rater.rate_many(states)["requested"] == 0 and len(client.calls) == 2

    # every request switches thinking off and asks for structured JSON
    for call in client.calls:
        assert call["thinking"] == {"type": "disabled"}
        assert call["output_config"]["format"]["type"] == "json_schema"
        assert "temperature" not in call and call["model"] == "claude-haiku-5-5"

    # a fresh cache object reads the same ratings back from disk
    again = RatingCache("claude-haiku-5-5", tmp_path)
    ratings, stop = again.lookup(np.stack([s[0] for s in states[:2]] + [board_rows("111/000/000")]), 3, 3)
    assert np.isfinite(ratings[:2]).all() and np.isfinite(stop[:2]).all()
    assert np.isnan(ratings[2]).all() and np.isnan(stop[2])
    assert ratings.shape == (3, 9) and ((ratings[:2] >= 0) & (ratings[:2] <= 1)).all()
    assert again.mean_usage() == (500.0, 200.0)


def test_thinking_is_off_for_every_supported_model_and_unsupported_models_are_refused(tmp_path):
    for model, setting in THINKING_OFF.items():
        client = MockClient()
        LLMRater(model, RatingCache(model, tmp_path), client=client).rate_one(board_rows("000/000/000"), 3, 3)
        assert client.calls[0]["thinking"] == setting and setting["type"] in ("disabled", "between_tools")
    assert THINKING_OFF["claude-sonnet-5-5"] == {"type": "between_tools"}  # "disabled" is a 400 on this model
    assert "claude-haiku-5-5" not in FALLBACK_MODELS  # it has no server-side fallback
    for model in ("claude-opus-5-5", "claude-fable-5-2", "gpt-4o-mini"):
        with pytest.raises(ValueError):
            LLMRater(model, RatingCache(model, tmp_path), client=MockClient())


def test_answers_from_a_fallback_model_and_refusals_are_not_used_as_ratings(tmp_path):
    from types import SimpleNamespace

    class Elsewhere(MockClient):
        """Pretends the request was declined and served by a different model."""

        def __init__(self, stop_reason):
            super().__init__()
            inner = self.messages.create

            def create(**kw):
                out = inner(**kw)
                return SimpleNamespace(model="claude-sonnet-5", stop_reason=stop_reason, content=out.content, usage=out.usage)

            self.beta.messages = SimpleNamespace(create=lambda betas=None, fallbacks=None, **kw: create(**kw))

    rows = board_rows("000/000/000")
    cache = RatingCache("claude-sonnet-5-5", tmp_path / "a")
    entry = LLMRater("claude-sonnet-5-5", cache, client=Elsewhere("end_turn")).rate_one(rows, 3, 3)
    assert entry["served_by"] == "claude-sonnet-5" and entry["ratings"] is not None
    assert cache.has(state_key(rows, 3, 3)) and not cache.usable(state_key(rows, 3, 3))
    assert np.isnan(cache.lookup(rows[None], 3, 3)[0]).all()

    cache = RatingCache("claude-sonnet-5-5", tmp_path / "b")
    entry = LLMRater("claude-sonnet-5-5", cache, client=Elsewhere("refusal")).rate_one(rows, 3, 3)
    assert entry["ratings"] is None and entry["note"] == "refusal"


def test_unusable_replies_are_retried_and_a_damaged_cache_file_still_loads(tmp_path):
    from types import SimpleNamespace

    class Garbled(MockClient):
        """Replies with something that is not the requested JSON until told otherwise."""

        def __init__(self):
            super().__init__()
            self.broken = True
            inner = self.messages.create

            def create(**kw):
                out = inner(**kw)
                if self.broken:
                    out = SimpleNamespace(model=out.model, stop_reason="end_turn", usage=out.usage,
                                          content=[SimpleNamespace(type="text", text="sorry, no")])
                return out

            self.messages = SimpleNamespace(create=create)

    rows = board_rows("000/000/000")
    client = Garbled()
    cache = RatingCache("claude-haiku-5-5", tmp_path)
    rater = LLMRater("claude-haiku-5-5", cache, client=client)
    assert rater.rate_many([(rows, 3, 3)])["failed"] == 1 and len(client.calls) == 3  # three attempts, then give up for now
    assert cache.has(state_key(rows, 3, 3)) and cache.needs_rating(state_key(rows, 3, 3))
    client.broken = False
    assert rater.rate_many([(rows, 3, 3)])["ok"] == 1  # the next run asks again instead of skipping it forever
    assert not cache.needs_rating(state_key(rows, 3, 3))

    with cache.path.open("a") as fh:
        fh.write('{"key": "3x3|111/000/000", "ratings": [[0.1, 0.')  # a run was killed mid-write
    again = RatingCache("claude-haiku-5-5", tmp_path)
    assert again.usable(state_key(rows, 3, 3)) and len(again) == 1


def test_cost_estimate():
    assert estimate_cost("claude-haiku-5-5", 1000, (750, 170)) == pytest.approx(1000 * (750 * 0.10 + 170 * 0.50) / 1e6)
    assert estimate_cost("claude-sonnet-5-5", 1000) > 10 * estimate_cost("claude-haiku-5-5", 1000)
    assert estimate_cost("some-unknown-model", 10) is None
