"""Unit tests for the rule-based difficulty controller (Day 4, step 5).

Every threshold comes from config/interview.yaml through load_interview(),
so these tests fail if the config and the controller drift apart.
"""
from __future__ import annotations

from agent.difficulty import DifficultyDecision, adapt_difficulty
from agent.config_loader import load_interview

CFG = load_interview().difficulty


def _adapt(
    scores: list[float],
    current: str = "medium",
    original: str = "medium",
    turns: int | None = None,
) -> DifficultyDecision:
    """Call the controller with the shipped config and junior level."""
    return adapt_difficulty(scores, current, original, "junior", turns, config=CFG)


def test_step_up_when_recent_average_reaches_the_threshold() -> None:
    """Average 4.33 over the window steps medium -> hard with no hint."""
    decision = _adapt([4.0, 4.5, 4.5])

    assert decision.decision == "step_up"
    assert decision.new_difficulty == "hard"
    assert decision.hint_flag is False
    assert "step_up_threshold" in decision.reason


def test_hold_when_average_sits_between_the_thresholds() -> None:
    """Average 3.17 is neither strong nor weak: difficulty stays put."""
    decision = _adapt([3.0, 3.5, 3.0])

    assert decision.decision == "hold"
    assert decision.new_difficulty == "medium"
    assert decision.hint_flag is False


def test_step_down_when_recent_average_drops_below_the_threshold() -> None:
    """Average 1.83 steps medium -> easy and raises the hint flag."""
    decision = _adapt([2.0, 1.5, 2.0])

    assert decision.decision == "step_down"
    assert decision.new_difficulty == "easy"
    assert decision.hint_flag is True
    assert "step_down_threshold" in decision.reason


def test_hint_flag_is_only_set_when_the_candidate_struggles() -> None:
    """Only the step-down rule (or a hold it gets guarded into) sets it."""
    assert _adapt([4.5, 4.5, 4.5]).hint_flag is False   # strong
    assert _adapt([3.0, 3.0, 3.0]).hint_flag is False   # normal
    assert _adapt([1.0, 1.0, 1.0], current="medium").hint_flag is True  # weak


def test_single_normal_answer_never_changes_difficulty() -> None:
    """One ordinary answer is not enough evidence to move (extremes excepted)."""
    decision = _adapt([3.5])

    assert decision.decision == "hold"
    assert decision.new_difficulty == "medium"
    assert "one answer" in decision.reason


def test_window_uses_only_the_last_three_answers() -> None:
    """Three old weak scores plus a strong recent window average steps up."""
    decision = _adapt([1.0, 1.0, 1.0, 5.0, 5.0, 5.0])

    assert decision.decision == "step_up"


def test_cooldown_blocks_a_change_until_enough_turns_passed() -> None:
    """Fewer than cooldown_turns since the last change -> hold with 'cooldown'."""
    decision = _adapt([5.0, 5.0], turns=CFG.cooldown_turns - 1)

    assert decision.decision == "hold"
    assert "cooldown" in decision.reason
    # the same scores are allowed once the cooldown has expired
    allowed = _adapt([5.0, 5.0], turns=CFG.cooldown_turns)
    assert allowed.decision == "step_up"


def test_floor_easy_never_steps_below_easy() -> None:
    """Weak scores at easy hold (with the hint flag kept) instead of breaking."""
    decision = _adapt([1.0, 1.0, 1.0], current="easy")

    assert decision.decision == "hold"
    assert decision.new_difficulty == "easy"
    assert "easy floor" in decision.reason
    assert decision.hint_flag is True  # struggling still deserves a hint


def test_ceiling_hard_never_steps_above_hard() -> None:
    """Strong scores at hard hold instead of inventing a level above hard."""
    decision = _adapt([5.0, 5.0, 5.0], current="hard")

    assert decision.decision == "hold"
    assert decision.new_difficulty == "hard"
    assert "hard ceiling" in decision.reason


def test_never_more_than_one_step_from_the_original_difficulty() -> None:
    """medium after an easy start cannot jump to hard; easy before hard cannot fall to easy."""
    up = _adapt([5.0, 5.0], current="medium", original="easy")
    down = _adapt([1.0, 1.0], current="medium", original="hard")

    assert up.decision == "hold" and "original difficulty easy" in up.reason
    assert down.decision == "hold" and "original difficulty hard" in down.reason
    # one step away from the original is still allowed
    allowed = _adapt([5.0, 5.0], current="easy", original="easy")
    assert allowed.decision == "step_up" and allowed.new_difficulty == "medium"


def test_every_decision_carries_a_single_line_reason() -> None:
    """--verbose prints the reason, so it must always be present and one line."""
    for scores in ([], [3.0], [3.0, 3.0, 3.0], [5.0, 5.0], [1.0, 1.0]):
        decision = _adapt(scores)
        assert decision.reason.strip()
        assert "\n" not in decision.reason
