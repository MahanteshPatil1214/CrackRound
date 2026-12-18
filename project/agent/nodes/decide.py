"""Decide node: follow_up, next_topic or end after each answer (Day 2 rules).

Rules, in order (thresholds come from config/interview.yaml, never hard-coded):
1. candidate typed "end"            -> end
2. time limit reached               -> end (Day 6: end.max_minutes)
3. N main questions asked           -> end (follow-ups don't count)
4. too many unusable answers in a row -> end (Day 6: end.max_skips)
5. last turn has no evaluation      -> advance (empty answer or evaluator error)
6. empty / "I don't know" answer    -> advance (never follow up aggressively)
7. follow-up cap already used       -> advance (cap from the plan item,
                                       config follow_up.max_per_topic as default)
8. topic average < min_topic_score  -> follow_up (weak answer)
9. correctness >= probe_min         -> follow_up (good answer, probe deeper)
10. otherwise                       -> next_topic (or end when plan is done)

Every branch records ``decision_reason`` so --verbose can explain itself,
and the runner turns the final reason into its one closing line.
"""
from __future__ import annotations

import time
from typing import Callable

from ..config_loader import InterviewConfig
from ..input_guard import VALID
from ..state import InterviewState
from ..text_utils import word_count


def _advance(state: InterviewState, reason: str) -> dict:
    """Move to the next planned topic, or end if the plan is exhausted."""
    try:
        index = state.plan.index(state.current_topic)
    except ValueError:
        index = -1
    if index + 1 >= len(state.plan):
        return {
            "decision": "end",
            "next_action": "end",
            "decision_reason": f"{reason}; plan exhausted",
        }
    return {
        "decision": "next_topic",
        "next_action": "ask",
        "current_topic": state.plan[index + 1],
        "decision_reason": reason,
    }


def _followup_cap(state: InterviewState, interview: InterviewConfig) -> int:
    """Follow-ups allowed on the current topic: the plan item's own cap,
    falling back to the config hard cap for states built without a plan."""
    if state.interview_plan is not None:
        item = state.interview_plan.item_for(state.current_topic)
        if item is not None:
            return item.max_followups
    return interview.follow_up.max_per_topic


def _is_unanswerable(answer: str, interview: InterviewConfig) -> bool:
    """Empty answers and short "I don't know" replies never get a follow-up."""
    text = answer.strip().lower()
    if not text:
        return True
    if word_count(answer) > interview.answers.unknown_max_words:
        return False
    return any(pattern in text for pattern in interview.answers.unknown_patterns)


def make_decide_node(
    interview: InterviewConfig,
) -> Callable[[InterviewState], dict]:
    """Build the decide node around the thresholds in config/interview.yaml."""

    def decide(state: InterviewState) -> dict:
        """Choose follow_up / next_topic / end and explain the choice."""
        if state.end_requested:
            return {
                "decision": "end",
                "next_action": "end",
                "decision_reason": "candidate typed 'end'",
            }

        # Day 6: wall-clock limit. The plan node stamps started_at; a state
        # built without the plan node carries 0 and skips this check.
        if state.started_at > 0:
            elapsed_minutes = (time.time() - state.started_at) / 60
            if elapsed_minutes >= interview.end.max_minutes:
                return {
                    "decision": "end",
                    "next_action": "end",
                    "decision_reason": (
                        f"time limit reached "
                        f"({interview.end.max_minutes} minutes)"
                    ),
                }

        # Day 6 (bug #3): too many unusable answers in a row (empty,
        # gibberish, ... never scored - the guard stamped a class other than
        # "valid") is checked BEFORE the question budget: when both trip at
        # the same decide (one good answer, then empties to the end), the
        # closing line must say why the answers stopped coming, not that the
        # question budget ran out. Evaluator failures keep verdict "valid"
        # and never trigger this.
        skips = 0
        for turn in reversed(state.history):
            if turn.evaluation is None and turn.input_class != VALID:
                skips += 1
            else:
                break
        if skips >= interview.end.max_skips:
            return {
                "decision": "end",
                "next_action": "end",
                "decision_reason": (
                    f"{skips} unusable answers in a row "
                    f"(max {interview.end.max_skips})"
                ),
            }

        # Non-follow-up turns count toward the question budget. A redirected
        # or hint-retried answer adds a turn for the same question and thus
        # consumes one turn of it, which keeps the limit a hard bound on
        # asked turns (the integration test pins mains == 5 turns).
        main_count = sum(1 for turn in state.history if not turn.is_follow_up)
        if main_count >= interview.max_main_questions:
            return {
                "decision": "end",
                "next_action": "end",
                "decision_reason": (
                    f"{main_count} main questions asked "
                    f"(max {interview.max_main_questions})"
                ),
            }

        if not state.history or state.history[-1].evaluation is None:
            return _advance(state, "no score for this turn (empty or unevaluated answer)")

        last = state.history[-1]
        if _is_unanswerable(last.answer, interview):
            return _advance(
                state, "empty or 'I don't know' answer - moving on without follow-up"
            )

        follow_up_cfg = interview.follow_up
        follow_ups = sum(
            1
            for turn in state.history
            if turn.topic == state.current_topic and turn.is_follow_up
        )
        cap = _followup_cap(state, interview)
        if follow_ups >= cap:
            return _advance(
                state,
                f"follow-up already asked on {state.current_topic} "
                f"({follow_ups}/{cap} allowed)",
            )

        topic_average = state.scores.get(
            state.current_topic, last.evaluation.average()
        )
        if topic_average < follow_up_cfg.min_topic_score:
            return {
                "decision": "follow_up",
                "next_action": "ask",
                "decision_reason": (
                    f"topic average {topic_average:.2f} < "
                    f"{follow_up_cfg.min_topic_score} and no follow-up yet"
                ),
            }

        correctness = last.evaluation.scores.get("correctness", 0)
        if correctness >= follow_up_cfg.probe_min_correctness:
            return {
                "decision": "follow_up",
                "next_action": "ask",
                "decision_reason": (
                    f"correctness {correctness} >= "
                    f"{follow_up_cfg.probe_min_correctness} - probing deeper"
                ),
            }

        return _advance(
            state,
            f"topic average {topic_average:.2f} >= "
            f"{follow_up_cfg.min_topic_score} and correctness "
            f"{correctness} < {follow_up_cfg.probe_min_correctness}",
        )

    return decide
