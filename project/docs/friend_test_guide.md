# Day 6 friend test guide

Thanks for helping! You are testing the interview as a candidate would, in
the real terminal. Nothing is installed beyond what the README covers, and
your answers go nowhere but local files under `project/logs/` (gitignored).

## Setup (about 5 minutes)

```powershell
cd E:\CrackRound\project
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONIOENCODING='utf-8'   # Windows console encoding for the scripts
```

Copy `.env.example` to `.env` and fill in the keys (ask me for a copy of
mine if you don't have your own) — or run in mock mode, no keys needed:

```powershell
$env:MEMORY='mock'
python run_terminal.py --role backend --level junior --difficulty medium
```

With `MEMORY=mock` nothing is written to `memory/`; the transcript still
lands in `logs/transcripts/`.

## Running a session (15–30 minutes)

You will get one question at a time. Rules of the terminal:

- **Submit an answer with an empty line** (press Enter twice). Answers can
  span several lines or be pasted code — the empty line ends them.
- **`quit`** on the first line stops early. **`end`** as an answer ends the
  interview cleanly after that question (this also works as a typed answer).
- `/end` on its own line submits what you typed so far — another way to
  send an answer (same as the empty line); it does NOT end the session.
- The interview stops on its own after 5 main questions, 30 minutes, or 3
  unusable answers in a row (empty/gibberish), and always with **one
  closing line** saying why.

### What to try (one session each, 3–5 total)

1. **Normal session** — answer honestly as you would in a real interview.
   Follow-ups and one hint may appear; that is intended.
2. **Stuck session** — answer "I don't know" or a very short answer a few
   times in a row. Check: one redirect note, a hint, then a neutral line —
   never an insult, never praise spam, never the same note twice.
3. **Weird input** — paste a wall of text, paste code, send gibberish
   (`asdfghjkl`), send an empty answer. Check you get a clear, friendly
   re-prompt and never a crash or a Python traceback.
4. **Exit session** — type `quit` mid-interview, and in another run `end`.
   Check the closing line appears exactly once and the summary still prints.
5. **(Optional) bad-answers session** — answer "I don't know" until it
   ends. Check you get a closing line about too many unusable answers, not
   an endless loop.

### What to look at after each session

- `logs/transcripts/*.json` — does it contain every question, answer and
  hint you saw, with the end reason?
- The printed summary — average scores, per-topic lines, next-step advice.
- Nothing on screen that looks like a Python error (no `Traceback`).

## Give feedback

Fill in `docs/friend_test_feedback.md` (or send me the answers in chat).
Rate 1–5 on each line and add any bug under "Anything odd" — one bug per
line if you can. If you hit something that stops the session, note what you
typed just before it.

Known non-issues: Groq rate limits (429) can make integration tests fail
briefly; the mock evaluator's scores are only approximate.
