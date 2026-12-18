# CrackRound — Interview Engine (Day 3: resume planning)

An agentic mock-interview coach for Indian engineers. The loop is
**plan -> ask -> wait for answer -> evaluate -> decide -> ask again | end**,
running in the terminal with a mock evaluator. Day 3 adds resume-aware
planning: an uploaded resume becomes an `InterviewPlan` whose questions cover
the candidate's own projects and skills.

## Quick start

```bash
cd project
pip install -r requirements.txt
cp .env.example .env        # then paste your Groq API key into LLM_API_KEY

python run_terminal.py                                  # no resume, core topics
python run_terminal.py --verbose --resume resume.txt    # text resume, analyzed at start
python run_terminal.py --verbose --resume-json data/sample_resumes/fresher_backend.json

python -m pytest tests/ -q     # 216 tests, no network or API key needed
python -m pytest tests/ -q -m integration   # 3 real-LLM tests, need LLM_API_KEY
```

To use a real model, get a free key at [console.groq.com/keys](https://console.groq.com/keys)
and put it in `.env` (the file is gitignored):

```env
LLM_PROVIDER=groq
LLM_MODEL=openai/gpt-oss-120b
LLM_API_KEY=gsk_...
LLM_BASE_URL=https://api.groq.com/openai/v1
```

Any other OpenAI-compatible API works too: set `LLM_PROVIDER=openai` plus its
`LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY`. With no `.env` at all, the
runner falls back to `LLM_PROVIDER=offline` (stub questions, no key).

Token usage is logged per call (`llm.client: llm call ...`) and summarized at
the end of every interview.

## How it works

```
START -> [analyze_resume] -> plan -> ask -> wait_for_answer -> guard -> evaluate -> decide -> ask
                                           ^                   |                             |
                                           +--- one redirect --+                             +--> end -> END
```

- **analyze_resume** — runs only when the session carries resume text (or is
  skipped entirely when the analysis was supplied with `--resume-json`).
  `RESUME_ANALYZER=mock|real` in `.env` picks the analyzer, so Dev B's real
  analyzer drops in with no graph change.
- **plan** — the planner LLM (`prompts/planner_v1.md`) proposes the plan;
  every rule is re-checked in code afterwards (`agent/planning.py`): warm-up
  first and easy, at least one `resume_project` naming a real project, topics
  only from core topics / resume skills / probe topics, a difficulty ramp that
  ends at the chosen difficulty, no duplicate topics, exact length. A reply
  that breaks a rule gets one repair attempt, then the deterministic default
  plan takes over.
- **ask** — the current `PlanItem` drives the turn: warm-up mode greets and
  asks an easy question, `skill_topic` gets its scope from the candidate's own
  resume, `resume_project` asks about a project they built (name, description,
  tech stack; `expected_points` 3-5) through `prompts/resume_project_v1.md`.
  Everything else renders `prompts/interviewer_v2.md` with `{{placeholders}}`
  via `llm/client.py`. Follow-ups include the candidate's previous answer.
- **wait_for_answer** — LangGraph `interrupt()`; the runner (or a test)
  resumes with `Command(resume=<answer>)`. The agent core never touches the UI.
- **guard** (Day 6) — classifies the answer with the rules in
  `config/input_guard.yaml` (empty, too short, gibberish, too long, echoes
  the question, copy-paste, off-topic); only an inconclusive verdict costs
  one small LLM check (`prompts/input_guard_v1.md`). An unusable answer
  gets **one** redirect line and the same question again — never the same
  redirect twice, and never an invented score: if the retry is unusable
  too, the turn stays unevaluated and decide moves on.
- **evaluate** — scores the turn through the configured `EvaluatorProtocol`
  implementation (`EVALUATOR` env var); long answers are truncated first.
- **decide** — end after `max_main_questions`, once `end.max_minutes` of
  wall-clock time have passed (the plan node stamps `started_at`), or after
  `end.max_skips` unusable answers in a row; follow-up while the plan item's
  `max_followups` allows it (config `follow_up.max_per_topic` as the default)
  and the score is weak or worth probing; otherwise next topic or end.
  Whatever the end reason, the runner prints one closing line
  (`end.closing_line`, reason included) and still saves memory, transcript
  and the summary.
- **resilience** — a failing question call retries once, then falls back to
  the question bank and the offline template; a failed follow-up becomes a
  normal opening; a failed evaluator leaves the turn unevaluated (decide
  just advances); and any unexpected crash stops the runner with one
  friendly config line (`end.crash_reason`) instead of a stack trace, with
  the memory/transcript/summary saves still running.

State (`agent/state.py`): `role, level, difficulty, resume_summary, plan,
interview_plan, resume_analysis, history, scores, weak_topics,
current_question, current_topic, turn_count, user_id, session_id` plus
internal control fields (`decision, next_action, is_follow_up, completed`).
`plan` stays the flat topic list the decide node walks; `interview_plan`
carries the full plan (kind, difficulty, follow-up cap, project ref, rationale).

## Configuration

| File | What it controls |
|---|---|
| `config/levels.yaml` | Level meaning (fresher/junior/mid), difficulty depth (easy/medium/hard), per-role topic scopes (`{{topic_scope}}`) |
| `config/interview.yaml` | `max_main_questions`, `pass_score`, every follow-up threshold and answer truncation limit, plus the `end` section (time limit, skip limit, closing line) |
| `prompts/planner_v1.md` (+ `planner_repair_v1.md`) | The plan the model must produce, and the one-shot repair wording |
| `prompts/interviewer_v2.md` | Interviewer behaviour (one question, no praise, warm-up greeting, never read the plan aloud, follow-ups quote the answer) |
| `prompts/resume_project_v1.md` | Question + `expected_points` for a project the candidate built |
| `.env` | `LLM_PROVIDER` (`groq`/`offline`/`openai`), `LLM_MODEL`, `LLM_API_KEY`, `LLM_BASE_URL`, `EVALUATOR` (`mock`/`real`), `RESUME_ANALYZER` (`mock`/`real`) |

## Resume input (Day 3)

```bash
python run_terminal.py --resume my_resume.txt            # text -> RESUME_ANALYZER at start
python run_terminal.py --resume-json data/sample_resumes/junior_frontend.json
python run_terminal.py --verbose --resume-json ...       # prints the plan + rationale first
```

- `--resume` passes plain text to the configured analyzer (the deterministic
  mock today, Dev B's `tools/resume_analyzer.py` once `RESUME_ANALYZER=real`).
- `--resume-json` takes an already-parsed `ResumeAnalysis`; the three files in
  `data/sample_resumes/` (fresher backend, junior frontend, mid backend) are
  exactly that shape and are what the demo runs use.
- PDF/DOCX need Dev B's `tools/resume_parser.py`, which has not merged yet, so
  they fail with a pointer to `--resume-json` instead of reading binary text.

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
- **Resume analyzer:** code against `agent/resume_contract.py`
  (`ResumeAnalysis`: `skills`, `projects[{name, description, tech_stack}]`,
  `experience_level`, `probe_topics`), expose `analyze_resume(text)` from
  `tools/resume_analyzer.py` and set `RESUME_ANALYZER=real`. Until then
  `agent/mock_resume_analyzer.py` returns a realistic fresher-backend analysis.
- **Memory:** interface stub in `memory/__init__.py` (`MemoryProtocol`).
- **Rubrics / evals:** directories `rubrics/` and `evals/` are reserved for you.

## Project structure

```
project/
  agent/            state.py, contracts.py, graph.py, planning.py (plan models + rules),
                    resume_contract.py, mock_resume_analyzer.py, mock_evaluator.py
  agent/nodes/      analyze_resume.py, plan.py, ask.py (ask + wait_for_answer),
                    evaluate.py, decide.py, end.py
  llm/client.py     the single LLM wrapper (provider swap, token logging)
  prompts/          planner_v1.md, interviewer_v2.md, resume_project_v1.md,
                    rationale/scope/intro templates + offline stub templates
  config/           levels.yaml, interview.yaml, question_bank.yaml
  data/sample_resumes/   fresher_backend.json, junior_frontend.json, mid_backend.json
  memory/ rubrics/ evals/   (Dev B)
  tests/            plan rules, planner fallback, resume questions, graph e2e,
                    decide rules, mock, contracts, integration (key needed)
  run_terminal.py   console runner (--resume / --resume-json / --verbose)
```

## Scope and assumptions (Day 3)

- The mock evaluator still scores deterministically from answer length
  (<10 words -> base 2, 10-39 -> base 3, >=40 -> base 4, plus small jitter),
  which lets tests force low/high decide outcomes; its rubric stays
  `technical_concept` (per-question rubrics are Dev B's area).
- If the planned topics run out before `max_main_questions`, the interview
  ends early with the plan marked "not asked" in the coverage summary.
- `LLM_PROVIDER=offline` is a deterministic dev stub: the planner stub echoes
  the default plan JSON, questions come from the offline templates. All prompt
  wording lives in `prompts/`, none in Python.
- Dev B's resume parser/analyzer are not merged: `--resume` reads plain text
  and the mock analyzer fills a realistic `ResumeAnalysis`; `--resume-json`
  feeds a pre-parsed one. `RESUME_ANALYZER=real` switches to Dev B's analyzer
  with no graph change.
- A resume without projects simply plans no `resume_project` item — the rules
  require one only when the resume actually lists projects (never invent one).
- Out of scope until Days 4-5: adaptive difficulty, memory across sessions,
  weak-topic tracking beyond the session, and the final report.

## Dev B — Day 1 deliverables

- **Real evaluator** (`agent/real_evaluator.py`): LLM-backed evaluator with
  structured JSON output, Pydantic schema validation, and retry logic. Uses
  `prompts/evaluator_v1.md` and loads rubrics from YAML. Set `EVALUATOR=real`
  in `.env` to activate.
- **Rubric loader** (`agent/rubric_loader.py`): loads rubric YAML files and
  formats criteria for prompt injection.
- **Technical concept rubric** (`rubrics/technical_concept.yaml`): correctness,
  depth, examples, clarity — each scored 1-5 with explicit definitions.
- **Sample QA set** (`evals/sample_qa.json`): 15 hand-made Q&A pairs (5 good,
  5 average, 5 bad) across backend topics with expected score ranges.
- **SQLite memory** (`memory/sqlite_store.py`): persistent storage for answers,
  sessions, and weak-topic tracking. Implements `MemoryProtocol`.

