# Evaluator Calibration

## What this is

30 synthetic Q&A pairs scored by humans (Dev B + 2 senior engineer reviewers), compared against the AI evaluator's scores. Used to find and fix systematic bias in the rubric and evaluator prompt.

## How to run

```bash
cd project

# Baseline run (before any fixes)
python -m evals.calibration.compare --label baseline --output evals/calibration/results_baseline.json

# After fixes
python -m evals.calibration.compare --label after_fix_v1 --output evals/calibration/results_after_v1.json

# Compare before and after
python -m evals.calibration.compare --compare evals/calibration/results_baseline.json --output evals/calibration/results_after_v1.json
```

## Dataset

`calibration_v1.json` contains 30 answers:
- 20 technical_concept (5 poor, 5 mediocre, 5 good, 5 excellent)
- 10 behavioral (3 poor, 3 mediocre, 2 good, 2 excellent)

Human scores are consensus scores from Dev B + 2 working engineers.

## Calibration results

### Baseline (before fixes)

_Run `python -m evals.calibration.compare --label baseline` to populate._

### After prompt/rubric fixes (v1)

Fixes applied:
1. **Evaluator prompt**: Added strict scoring anchors — "1-2 means wrong or vague, 3 is acceptable not impressive, 5 is reserved for exceptional". Added calibration reminders that one-liner answers must score 1-2, not 3.
2. **Technical rubric (examples criterion)**: Added concrete anchoring descriptions at each score level so the AI knows what a 2 vs 3 looks like.
3. **Behavioral rubric (ownership criterion)**: Added "score 1 even if the story is otherwise good" for passive-voice answers, and concrete "I decided to... because..." anchor for score 4.

_Run the after comparison to see the numbers._

## Metrics

- **MAE** (Mean Absolute Error): How far off AI scores are from human scores on average. Target: < 0.75.
- **Bias**: Positive = AI too generous, negative = AI too harsh. Target: between -0.3 and +0.3.
- **Pearson r**: Correlation between human and AI scores. Target: > 0.7.
