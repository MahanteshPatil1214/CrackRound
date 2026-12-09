"""Rule-based difficulty controller (Day 4): step up, hold, step down.

The controller is deterministic code, never an LLM: it averages the most
recent answer scores (each answer's score is the mean of its rubric scores)
and compares them with the thresholds in config/interview.yaml. Guardrails
(one step at a time, floor/ceiling, original-difficulty limit, cooldown)
are applied after the rules, so the difficulty can only move inside a safe
band. Every decision carries a one-line ``reason`` for --verbose.
"""
from __future__ import annotations

from typing import Literal, Sequence

from pydantic import BaseModel, Field

from .config_loader import DifficultyControllerConfig, load_interview

DifficultyLevel = Literal["easy", "medium", "hard"]
DifficultyAction = Literal["step_up", "hold", "step_down"]

# easy < medium < hard: the order every step/guard rule works in.
RANK: dict[str, int] = {"easy": 0, "medium": 1, "hard": 2}
NAME: dict[int, str] = {rank: name for name, rank in RANK.items()}


class DifficultyDecision(BaseModel):
    """One controller verdict for the answer that was just evaluated."""

    decision: DifficultyAction = Field(
        description="step_up / hold / step_down (rule verdict after guardrails)"
    )
    new_difficulty: DifficultyLevel = Field(
        description="Difficulty to ask the next question at (== current on hold)"
    )
    hint_flag: bool = Field(
        default=False,
        description="True when the candidate is struggling and deserves a hint",
    )
    reason: str = Field(min_length=1, description="One line explaining the verdict")


class DifficultyChange(BaseModel):
    """One applied difficulty change, kept in state for --verbose and the summary."""

    turn: int = Field(ge=1, description="Question number when the change happened")
    old: DifficultyLevel = Field(description="Difficulty before the change")
    new: DifficultyLevel = Field(description="Difficulty after the change")
    reason: str = Field(min_length=1, description="Controller's one-line reason")


def _neighbour(level: DifficultyLevel, delta: int) -> DifficultyLevel:
    """One step up (+1) or down (-1), clamped to the easy..hard band."""
    return NAME[min(2, max(0, RANK[level] + delta))]  # type: ignore[return-value]


def _hold(current: DifficultyLevel, reason: str, hint: bool = False) -> DifficultyDecision:
    """Build a hold decision that keeps the current difficulty."""
    return DifficultyDecision(
        decision="hold", new_difficulty=current, hint_flag=hint, reason=reason
    )


def _guardrails(
    decision: DifficultyDecision,
    current: DifficultyLevel,
    original: DifficultyLevel,
    turns_since_change: int | None,
    cfg: DifficultyControllerConfig,
) -> DifficultyDecision:
    """Clamp a rule verdict to the safe band; keep hint_flag from the rules.

    Order: floor/ceiling first, then the original-difficulty limit, then the
    cooldown. Each blocked change becomes a hold whose reason names the rule.
    """
    if decision.decision == "hold":
        return decision
    hint = decision.hint_flag

    # 1. never below easy / above hard (and only ever one step at a time,
    #    because the rule verdicts already move by exactly one step).
    if decision.decision == "step_down" and RANK[current] == 0:
        return _hold(current, "already at the easy floor - cannot step down", hint)
    if decision.decision == "step_up" and RANK[current] == 2:
        return _hold(current, "already at the hard ceiling - cannot step up", hint)

    # 2. never more than one step away from the originally chosen difficulty.
    target = decision.new_difficulty
    if abs(RANK[target] - RANK[original]) > 1:
        return _hold(
            current,
            f"cannot move to {target}: more than one step from the original "
            f"difficulty {original} - holding",
            hint,
        )

    # 3. cooldown: too soon after the last change (None = none yet).
    if turns_since_change is not None and turns_since_change < cfg.cooldown_turns:
        return _hold(
            current,
            f"cooldown: {turns_since_change} turn(s) since the last change, "
            f"need {cfg.cooldown_turns} - holding",
            hint,
        )
    return decision


def _rules(
    recent_scores: Sequence[float],
    current: DifficultyLevel,
    cfg: DifficultyControllerConfig,
) -> DifficultyDecision:
    """Apply the step up / hold / step down rules (guardrails come after).

    1. no scores yet                        -> hold
    2. exactly one score                    -> act only at/beyond the extremes
    3. average of the last ``window`` scores >= step_up_threshold   -> step_up
    4. average below step_down_threshold    -> step_down (+ hint_flag)
    5. otherwise                            -> hold
    """
    scores = [float(score) for score in recent_scores]
    if not scores:
        return _hold(current, "no evaluated answers yet - difficulty unchanged")

    if len(scores) == 1:
        score = scores[0]
        if score <= cfg.extreme_low:
            return DifficultyDecision(
                decision="step_down",
                new_difficulty=_neighbour(current, -1),
                hint_flag=True,
                reason=(
                    f"single answer {score:.2f} <= extreme_low "
                    f"{cfg.extreme_low} - stepping down"
                ),
            )
        if score >= cfg.extreme_high:
            return DifficultyDecision(
                decision="step_up",
                new_difficulty=_neighbour(current, +1),
                hint_flag=False,
                reason=(
                    f"single answer {score:.2f} >= extreme_high "
                    f"{cfg.extreme_high} - stepping up"
                ),
            )
        return _hold(
            current,
            f"single answer {score:.2f} is inside the normal range - "
            "no difficulty change after one answer",
        )

    window = scores[-cfg.window :]
    average = sum(window) / len(window)
    if average >= cfg.step_up_threshold:
        return DifficultyDecision(
            decision="step_up",
            new_difficulty=_neighbour(current, +1),
            hint_flag=False,
            reason=(
                f"average {average:.2f} over the last {len(window)} answers "
                f">= step_up_threshold {cfg.step_up_threshold} - stepping up"
            ),
        )
    if average < cfg.step_down_threshold:
        return DifficultyDecision(
            decision="step_down",
            new_difficulty=_neighbour(current, -1),
            hint_flag=True,
            reason=(
                f"average {average:.2f} over the last {len(window)} answers "
                f"< step_down_threshold {cfg.step_down_threshold} - stepping down"
            ),
        )
    return _hold(
        current,
        f"average {average:.2f} over the last {len(window)} answers is between "
        f"{cfg.step_down_threshold} and {cfg.step_up_threshold} - holding",
    )


def adapt_difficulty(
    recent_scores: Sequence[float],
    current: DifficultyLevel,
    original: DifficultyLevel,
    level: str,
    turns_since_change: int | None,
    config: DifficultyControllerConfig | None = None,
) -> DifficultyDecision:
    """Decide the next difficulty: rules first, then the guardrails.

    Parameters
    ----------
    recent_scores
        Per-answer scores (mean of that answer's rubric scores), oldest first.
    current
        Difficulty in use right now.
    original
        Difficulty the candidate chose for this session (the guardrail anchor).
    level
        Candidate level (fresher/junior/mid). The rules are level-independent:
        difficulty only moves inside the level band.
    turns_since_change
        Turns since the last difficulty change, or None when there has been
        no change yet (no cooldown applies).
    config
        Thresholds to use; defaults to config/interview.yaml (loaded once).
    """
    cfg = config or load_interview().difficulty
    decision = _rules(recent_scores, current, cfg)
    return _guardrails(decision, current, original, turns_since_change, cfg)
