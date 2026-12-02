# Agentic AI Interview Coach

> A made-in-India agentic AI system that interviews engineers the way real interviewers do, evaluates them honestly, and takes them from where they are to where the real interview is.

---

## 1. Problem

Many engineers are technically good but fail interviews. Existing platforms don't fix this:

- **HackerRank / HackerEarth** test coding, not explaining, follow-ups, or communication.
- **AI interviewers (e.g. HackerRank's)** often ask high-level questions. A fresher gets crushed, feels incapable, and never returns.
- **Generic mock-interview tools** ask a fixed list of questions, give generic praise, and ignore the candidate's resume and the Indian hiring context.

**Core insight:** calibrated difficulty and honest, specific feedback keep users coming back and actually prepare them for real interviews.

## 2. Vision

An interviewer that **plans, adapts, remembers, and evaluates honestly**. It starts at the candidate's level, pushes them gradually toward real interview difficulty, and never feels fake.

**Positioning:** *"The mock interview that starts where you are and takes you to where the real interview is."*

## 3. Scope

### In scope (Phase 1: the agent)
- Role selection: Frontend, Backend, Full-stack, Data / AI, etc.
- Level selection: Fresher / Junior / Mid / Senior
- Difficulty selection: Easy / Medium / Hard
- Resume upload (PDF) and topic selection
- Adaptive interview with follow-ups
- Strict rubric-based evaluation
- Final feedback report
- Memory of weak areas

### Out of scope for now (Phase 2: SaaS, added later)
- User management and authentication
- Pricing plans and payments (UPI / Razorpay)
- Usage limits, admin dashboard

> This is an **agentic AI project first**, not a SaaS product. The business layer wraps around the agent later.

## 4. What makes it agentic

A chatbot asks a fixed list of questions. This system:

| Behavior | How |
|---|---|
| **Plans** | Builds an interview plan from resume, role, level, difficulty |
| **Decides** | At each turn: follow up, go deeper, switch topic, or end |
| **Uses tools** | Resume parser, question bank search, code runner, scoring helpers |
| **Remembers** | Weak topics within a session and across sessions |
| **Adapts** | Raises or lowers difficulty from running performance |

## 5. Agent architecture

1. **Resume Analyzer** – extracts skills, projects, experience level; finds what to probe.
2. **Planner** – creates the interview plan (topics, order, starting difficulty).
3. **Interviewer** – conducts the conversation, asks questions, chooses follow-ups. Warm and conversational.
4. **Evaluator** – scores each answer strictly against a rubric. Kept separate from the interviewer so it stays honest.
5. **Difficulty Controller** – adjusts difficulty based on running scores.
6. **Memory** – stores answers, scores, weak topics.
7. **Report Agent** – builds the final report with quotes from the candidate's answers and model answers.

### Core loop

```
Plan -> Ask -> Candidate answers -> Evaluate -> Decide next action
         ^                                           |
         |---- follow-up / harder / easier / new topic
                                                     |
                                             (end) -> Final report
```

## 6. Levels vs difficulty

These are **different axes**.

| Level | Focus |
|---|---|
| Fresher / Junior | Fundamentals, small problems, debugging, "explain this concept" |
| Mid | Trade-offs, project depth, some design |
| Senior | System design, scaling, leadership, handling ambiguity |

**Difficulty** adjusts within the level band. A junior on "Hard" gets tricky edge cases in core concepts, not senior system design.

### Adaptive behavior
- Start at the chosen level and difficulty.
- If the candidate answers ~3 questions well, step up.
- If they struggle, step down and offer a hint.
- Self-selection is unreliable (freshers often pick "Hard" to prove themselves, or "Easy" out of fear), so the agent corrects in real time.

## 7. Honest evaluation (the heart of the project)

### What makes AI feedback feel fake
- Generic praise ("Great answer!") after everything
- Follow-ups that ignore what the user said
- Questions unrelated to the resume
- Feedback that could apply to anyone
- Confident but technically wrong statements

### How we avoid it
1. **Quote the user's answer back.** Example: *"You said 'it just works faster' about indexing but didn't explain why. An interviewer would push here."*
2. **Fixed rubric per question type.**
   - Technical concept: correctness, depth, examples, clarity
   - Behavioral / HR: structure (STAR), ownership, specificity
3. **Separate Interviewer and Evaluator agents.**
4. **Show a model answer** at the candidate's level.
5. **Admit uncertainty** ("this part may be correct, please verify").
6. **Calibrate against humans.** Have 5–10 working engineers score the same 30–50 answers and compare with the AI.

### Honest but not discouraging
- Show progress ("you improved on SQL joins since last session")
- Frame gaps as "next things to learn," not "you failed"
- Open with a confidence-building warm-up question
- Ramp difficulty gradually toward real interview level
- Never inflate scores. Kindness in tone, honesty in content.

## 8. India-specific differentiators

- **Company-style tracks:** service companies (TCS, Infosys, Wipro) vs product companies (Zoho, Razorpay, Flipkart) vs Amazon-style behavioral rounds
- **Campus placement flow:** aptitude, technical, HR rounds
- **Communication practice:** structure and clarity of explanation (not accent); Hinglish support in voice mode later
- **Real Indian interview questions:** "Tell me about yourself," "Why should we hire you," notice period, salary expectations, career gaps, relocation, service-to-product switch
- **(Later)** UPI pricing, mobile-friendly, works on weak internet

## 9. Tech stack

| Layer | Choice |
|---|---|
| Orchestration | LangGraph (state + branching loop); CrewAI is an alternative |
| LLM | Any strong model via API |
| Session state | LangGraph state |
| Long-term memory | SQLite (swap to Postgres later); optional vector DB |
| Tools | PDF resume parser, question bank, optional code sandbox |
| UI | Streamlit or Gradio (kept simple) |
| API (later) | FastAPI |

## 10. Project structure

```
project/
  agent/          # LangGraph graph, nodes, state
  prompts/        # prompts kept separate from code
  rubrics/        # evaluation rubrics per question type
  tools/          # resume parser, question bank, scoring helpers
  memory/         # storage layer behind a simple interface
  api/            # FastAPI wrapper (added later)
  ui/             # Streamlit now, web app later
  evals/          # test answers, human-vs-AI score comparisons
  project.md
  README.md
```

## 11. Design rules (so Phase 2 is easy)

- **Keep the agent core standalone.** It takes input (role, level, difficulty, resume, answer) and returns output (next question, scores, report). UI, login, and payments wrap around it.
- Give every run a `user_id` and `session_id`, even with one test user.
- Put memory behind an interface (`save_answer`, `get_weak_topics`) so storage can be swapped.
- Log token usage per session from day one to learn the real cost per interview.
- Keep prompts and rubrics in separate files for fast tuning.

## 12. Build roadmap

| Step | Task |
|---|---|
| 1 | Interviewer + Evaluator loop in the terminal (text only) |
| 2 | Resume parsing + Planner |
| 3 | Adaptive difficulty controller |
| 4 | Memory across sessions |
| 5 | Final report with quotes and model answers |
| 6 | Streamlit UI |
| 7 | Evaluation: human-vs-AI scoring comparison |
| 8 | Company-style tracks (service / product / behavioral) |

## 13. Phase 2 (later)

Login (Google sign-in) -> FastAPI backend -> database for users and history -> UPI payments via Razorpay -> usage limits per plan -> voice interviews (Hinglish) -> more roles and company tracks.

## 14. Risks

- **AI scoring too generous or wrong:** mitigate with rubrics, separate evaluator, human calibration.
- **Voice latency and cost:** start with text; add voice later.
- **Retention (people use mock tools only while job hunting):** progress tracking and a personalized improvement path.
- **Crowded market:** win one audience first (Indian freshers and juniors), then expand.

## 15. Success criteria

- Candidates say the feedback was specific and useful, not generic.
- AI scores are close to human interviewer scores on a test set.
- Test users (10+ job seekers) want to do a second session.
- README includes a clear "how I tested the honesty of evaluation" section.

## 16. Next step

Define the LangGraph state and node skeleton for the Interviewer + Evaluator loop, then run the first interview in the terminal.