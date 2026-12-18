# Day 6 bug list

Every friend-test bug lands here first (id assigned in order), then gets
fixed with a regression test in one commit referencing its id:
`fix(<area>): <short description> (refs bug #<id>)`. Severity: high =
crash/data loss, medium = wrong behaviour, low = cosmetic. Owner: Dev A or
Dev B. Status: open / in progress / fixed / won't fix.

| id | description | severity | owner | status |
|----|-------------|----------|-------|--------|
| 1 | Ctrl+C or Ctrl+D at the role/level/difficulty menu crashes with a raw Python traceback (EOFError/KeyboardInterrupt in `choose` - `main` has no handler) | medium | Dev A | fixed |
| 2 | Friend guide says "`/end` on an empty line also ends the session", but `/end` submits the answer (empty answer -> redirect + skip count); the runner prompt and `test_run_terminal.py` pin submit behavior | low | Dev A | fixed |
| 3 | When the skip limit and the question limit trip at the same decide (e.g. one good answer, then empty answers to the end), the closing line reports "5 main questions asked" instead of the skip reason - decide checked the question limit before the skip limit | low | Dev A | fixed |
