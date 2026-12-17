# Post draft

I built a benchmark for bug attribution and then reported the parts that went wrong.

The question: given a failing test and five candidate functions from one module, can a small model name the function and the line that caused the failure?

I made the cases by injecting one-line bugs into three open-source libraries (toolz, boltons, tabulate) and into my own agent harness. 2,220 mutants tried, 780 became cases, split 80/20 by function.

On 162 held-out cases, gemini-3.1-flash-lite named the right function 74.1% of the time (95% interval 66.8 to 80.2), the right line number 40.7% of the time, and the right cause category 57.4% of the time, against a 32.1% baseline for always guessing the most common category.

Three things I got wrong and kept in the repo:

1. My first line-accuracy number was scored against text the model never sees. It was measuring the model copying the traceback. The real number is 13.6%, not 25.3%.
2. A prompt change I preregistered moved nothing. Paired test, p = 0.36. That is the finding.
3. I tried to build a set from real historical fixes. 124 candidates, 5 verified cases, 0 from 71 recent ones. Real fixes usually have no single pointable line, which is exactly what an injector-generated benchmark cannot measure.

Everything is in the repo, including the case file and the refused candidates with their reasons.
