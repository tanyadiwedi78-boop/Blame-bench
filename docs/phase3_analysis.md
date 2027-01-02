# Phase 3: failure analysis on the 162 eval cases, before any prompt change

Same 162 answers as Phase 2, re-read. No new model calls in this analysis.

## First finding: the evidence-line metric was measuring something the model cannot see

The prompt shows the pre-fix source of each candidate function. The scorer compared the answer's quoted text against the *post-mutation* line (`line_after`). That text appears in the candidate source for 7 of the 162 cases, and the pre-fix text (`line_before`) appears in 162 of 162.

Consequence, measured: under the old rule 41 answers counted as line-correct (0.2531). Every one of those 41 quoted text that appears in the traceback, and 0 of them are correct when the quoted text is compared with the pre-fix line. So the 0.2531 was the model copying the mutated line out of the traceback, not reading the code.

Corrected evidence-line accuracy on the same answers, comparing with the pre-fix text: 22 of 162 = 0.1358. Right line number, text ignored: 66 of 162 = 0.4074.

## Wrong answers grouped by cause

| kind | n | function | right line number | quoted pre-fix text | quoted a line that exists in the source | wrote a line that exists nowhere |
| --- | --- | --- | --- | --- | --- | --- |
| wrong_variable | 52 | 0.8269 | 0.5962 | 0.0385 | 0.4423 | 0.5577 |
| remove_return | 48 | 0.6042 | 0.2708 | 0.2292 | 0.9792 | 0.0208 |
| invert_condition | 32 | 0.6562 | 0.125 | 0.125 | 1.0 | 0.0 |
| swap_operator | 15 | 1.0 | 0.8 | 0.0 | 0.2 | 0.8 |
| wrong_constant | 10 | 0.8 | 0.4 | 0.3 | 0.8 | 0.2 |
| flip_comparison | 5 | 0.8 | 0.4 | 0.4 | 1.0 | 0.0 |
| all | 162 | 0.7407 | 0.4074 | 0.1358 | 0.7284 | 0.2716 |

Three distinct failure groups, with counts:

1. **Writes the line it would have written** (the repair, not the evidence). 44 of 162 answers quote text that exists nowhere in the candidate source, and it concentrates in swap_operator (12 of 15) and wrong_variable (29 of 52). Example: shown `raise ValueError(... + ...)`, it answers with the same line using `-`. It is doing the fix, not naming the evidence.
2. **Copies the traceback line**. 54 of 162 answers quote text that appears in the traceback, and that is the whole of the old line score.
3. **Misreads the operation**. Where the function is right but the kind is wrong, invert_condition is the big one: of its 32 cases the function is right in 21 and the category right in only 5. Its wrong categories are remove_return 6, wrong_constant 5, wrong_variable 4. remove_return and wrong_variable also swap with each other 10 times.

Function errors: of the 42 wrong functions, the true function sat at candidate position 3 in 33 of them, and the model picked position 4 (15) or position 1 (10) instead. It is choosing a neighbour, not a random function.

## The one change proposed for this round

Target: failure group 1 and 2, the evidence line, because it is the metric that is worst (0.1358) and the one the old scoring flattered.

In `blamebench/prompt.py`, rules 6 and 7 become:

```
6. evidence_line is the path, a colon, the line number, a colon, then the source text of that line with the leading spaces removed.
7. Copy that line exactly as it appears in the CANDIDATE FUNCTIONS block. Do not correct it, do not reformat it, and do not write the version you would have written. The candidates show the code as it is now, and the evidence line must be a line that exists in that text.
8. When the cause is a wrong operator, constant or variable, quote the line that holds the wrong part, not the line that would replace it.
```
Rules 1 to 5, 8 and 9 stay as they are, renumbered. This is the only change in this round: no change to the traceback, the candidate window, the model or the temperature.

## What it should move, and what it could break

Predicted: evidence-line accuracy (corrected rule) rises from 0.1358 toward the 0.4074 that the right line number already reaches, since the model picks the right line 40% of the time and the gap is mostly that it writes a repaired line instead of the real one. Expect the biggest jump on swap_operator and wrong_variable, which are the two kinds that write the repair.

Risks, stated before the run:

- Under the old scorer this change would look like a large regression, because the old scorer was rewarding the traceback copy. The re-run must be scored with the corrected rule, and both numbers reported.

- Forcing a verbatim quote may pull attention away from the failure and cost category accuracy (currently 0.5741), especially on invert_condition, which is already the weakest at 0.1562.

- It may also push the model to quote the first plausible line it sees, raising 'right text, wrong line number'.

## Known limitation, not fixed in this round

All five candidates come from one module, so file-level accuracy is 1.0 by construction and the task is easier than real attribution, where the file has to be found among many. Fix for Phase 6: draw the candidate window from the whole repository, or at least from several modules, and score file match as a real metric. That changes the case format, so it is a Phase 6 decision, not a Phase 3 one.
