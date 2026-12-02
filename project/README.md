# CrackRound — Interview Engine (Day 1)

An agentic mock-interview coach for Indian engineers. Day 1 delivers the core
loop: **plan -> ask -> wait for answer -> evaluate -> decide -> ask again | end**,
running in the terminal with a mock evaluator.

## Quick start

```bash
cd project
pip install -r requirements.txt
cp .env.example .env        # works out of the box: LLM_PROVIDER=offline, EVALUATOR=mock
python run_terminal.py      # pick role, level, difficulty; answer 5 questions
python -m pytest tests/ -q  # 19 tests, no network or API key needed
```

To use a real model (any OpenAI-compatible API), edit `.env`:

```env
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o-mini
LLM_API_KEY=sk-...
LLM_BASE_URL=https://api.openai.com/v1
```

Token usage is logged per call (`llm.client: llm call ...`) and summarized at
the end of every interview.

## How it works

```
START -> plan -> ask -> wait_for_answer -> evaluate -> decide -> ask
                                                   |              |
                                                   +-----------> end -> END
```

- **plan** — picks topics from a hard-coded per-role list (resume-based
  planning arrives Day 3).
- **ask** — renders `prompts/interviewer_v1.md` with `{{placeholders}}` and
  calls the LLM through `llm/client.py`. Follow-ups include the candidate's
  previous answer so the question refers to what was actually said.
- **wait_for_answer** — LangGraph `interrupt()`; the runner (or a test)
  resumes with `Command(resume=<answer>)`. The agent core never touches the UI.
- **evaluate** — scores the turn through the configured `EvaluatorProtocol`
  implementation (`EVALUATOR` env var).
- **decide** — Day-1 rules: end after 5 questions; follow-up if the average
  score is below 3 and this topic has no follow-up yet; otherwise next topic.

State (`agent/state.py`): `role, level, difficulty, resume_summary, plan,
history, scores, weak_topics, current_question, current_topic, turn_count,
user_id, session_id` plus internal control fields (`decision, next_action,
is_follow_up, completed`). Every run carries `user_id` and `session_id`.

## Configuration

| File | What it controls |
|---|---|
| `config/levels.yaml` | Level meaning (fresher/junior/mid), difficulty depth (easy/medium/hard), `max_questions`, `pass_score` |
| `prompts/interviewer_v1.md` | Interviewer behaviour (one question, no praise, follow-ups quote the answer) |
| `.env` | `LLM_PROVIDER`, `LLM_MODEL`, `LLM_API_KEY`, `LLM_BASE_URL`, `EVALUATOR` |

## For Dev B (contracts)

Code against `agent/contracts.py` — the graph never changes:

```python
class EvaluatorInput:  question, answer, rubric_type, level
class EvaluatorOutput: scores (criterion -> 1..5), evidence_quotes, feedback,
                       confidence (0..1), model_answer   # average() helper included
class EvaluatorProtocol: evaluate(input: EvaluatorInput) -> EvaluatorOutput
```

- **Real evaluator:** create `agent/real_evaluator.py` with a `RealEvaluator`
  class implementing `EvaluatorProtocol`, then set `EVALUATOR=real` in `.env`.
  `agent/nodes/evaluate.py::load_evaluator` picks it up; the graph is untouched.
- **Memory:** interface stub in `memory/__init__.py` (`MemoryProtocol`).
- **Rubrics / evals:** directories `rubrics/` and `evals/` are reserved for you.

## Project structure

```
project/
  agent/            state.py, contracts.py, graph.py, mock_evaluator.py
  agent/nodes/      plan.py, ask.py (ask + wait_for_answer), evaluate.py, decide.py, end.py
  llm/client.py     the single LLM wrapper (provider swap, token logging)
  prompts/          interviewer_v1.md + offline stub templates
  config/levels.yaml
  memory/ rubrics/ evals/   (Dev B)
  tests/            e2e scripted interview, decide rules, mock, contracts
  run_terminal.py   console runner
```

## Day 1 scope and assumptions

- Mock evaluator only; its scores are deterministic from answer length
  (<10 words -> base 2, 10-39 -> base 3, >=40 -> base 4, plus small jitter),
  which lets tests force low/high decide outcomes.
- `LLM_PROVIDER=offline` is a deterministic dev stub so the loop runs with no
  API key; prompts still live in `prompts/` (two tiny offline templates).
- All Day-1 questions use rubric `technical_concept`; per-question rubrics
  arrive with resume-based planning (Day 3).
- If the planned topics run out before 5 questions, the interview ends.
- Not built yet (later days): resume parsing, adaptive difficulty, memory
  logic, real evaluator, reports, UI.
