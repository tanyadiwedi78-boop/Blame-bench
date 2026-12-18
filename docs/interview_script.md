# Interview script

Six questions, in the order they get asked, with the real numbers and the sentence to say. Nothing here is rounded up.

## 1. What problem is this? An agent that blames the wrong file wastes your afternoon. When should you trust its answer?

"When it beats a baseline by more than its interval, and when I can tell you where it fails.

Concretely: given a failing test and five candidate functions from one module, the model names the function and the line. On 162 held-out cases it names the right function 74.1% of the time, interval 66.8 to 80.2. The baselines on the same cases: always naming the first candidate scores 0.0, always naming the most common function scores 3.1%, and random among five is 20%. So 74% is not a coin flip dressed up.

The other half of the answer is when not to trust it. Three of the six bug kinds have too few eval cases to say anything, and I label them underpowered instead of quoting their numbers. And these are injected one-line bugs, not real ones, so the honest use is as a signal about where to look, not as a verdict."

## 2. How did you build the data and why is it valid?

"A script edits one line inside one function of a real library, runs the suite, and keeps the case only when a test that passed now fails. The ground truth is exact because the script made the change.

780 cases came from 2,220 mutants tried across toolz, boltons, tabulate and my own harness, at pinned commits, all permissively licensed. The other 1,440 were dropped with a recorded reason, so the funnel is checkable rather than asserted.

Two things make it valid rather than just large. The split is by function, not by case, at seed 42: 618 train, 162 eval, so the same function never sits on both sides. And the case file is committed, so anyone can regenerate the exact split and re-derive the number without re-running the injector.

What I do not claim: the five candidates come from one module, so file accuracy is 1.0 by construction and I do not report it. The task is easier than real attribution."

## 3. What is the metric, and what does it have to beat?

"Three metrics, each with a 95% interval, each against a trivial baseline on the same cases.

Top-1 function is the headline: 74.1%, interval 66.8 to 80.2, against always-first 0.0, always-most-common 3.1%, and chance 20%. Cause category is 57.4%, interval 49.7 to 64.8, against always-most-common-category 32.1%.

The line has two numbers on purpose. Right line number is 40.7%, interval 33.5 to 48.4. Quoting that line's text exactly is 13.6%, interval 9.1 to 19.7. The second is stricter and much lower, and it is the one that catches a model inventing a line.

Function is the headline because it is the decision that routes a bug to a person. And I report intervals because at 162 cases a three-point move is noise, and I learned that the hard way.

There is a fourth measurement I would bring up myself: calibration. When the model says it is 90% sure, it is right 80% of the time on the function and 47% on the line. Expected calibration error is 0.16 for the function, 0.50 for the line, 0.33 for the category, and every one of the 162 answers states 0.80 or higher, so the confidence number never admits doubt. That is the finding I would rather talk about than 74%, because it says you cannot use its confidence to decide when to trust it."

## 4. What did you learn from the failures?

"Three things, and each one changed what I did next.

The line metric was wrong. My first line number was 25.3% and it was measuring the model copying the mutated line out of the traceback, because the scorer compared the answer with text the model never sees. Checking the metric against the prompt found it. The true number is 13.6%.

A prompt change moved nothing. I preregistered a change that requires the model to quote the line as it appears in the source, re-ran the same 162 cases, and got 74.1% to 71.0% on function, 40.7% to 37.0% on line number, with a paired exact test at p = 0.36 and p = 0.18. The rate at which it invented a line did not move at all. The model understood the instruction and did not follow it, so firmer wording was not the lever.

It is also badly calibrated: overconfident on all three metrics, worst on the line, and it never states a confidence below 0.80. A gate that trusted high confidence would act on 133 of 162 cases and be right 80% of the time, which is barely better than acting on all of them.

The repair step inherits the attribution error. I pointed my second repo at four red builds and got 0 back to green. Two failed because the model named the wrong change type, so the edit generator built the wrong family of edits. Two because the search gave up after one and three attempts. That coupling is the reason attribution matters: a wrong attribution cannot be rescued downstream."

## 5. Does training help? One model, before and after.

"The experiment is set up and the number does not exist yet, so I will not quote one.

The design changed once and the change is the interesting part. My first version compared the fine-tuned adapter against the Gemini number at the top of this page, which is a cross-model comparison: two different models on two different sets of weights. A gap there could be the training, or it could just be that one base model is better than the other. So the notebook now scores the exact untuned Qwen2.5-1.5B-Instruct on the same 162 eval cases first, trains the LoRA, then scores the adapter on those same 162 cases. Same prompt, same visible inputs, same greedy decoding, same scorer, frozen cases. Gemini stays in the README as a separate reference row, clearly labelled as a different model, and never as a before and after.

Parse failures are reported separately for each run and the accuracy columns are computed over the cases that answered. The comparison also prints a paired version over only the cases both runs answered, so an adapter that suddenly answers more cases cannot look better by being scored on a different subset.

What is ready: 614 prompt and answer pairs from the train split only, with the target line taken from the source the model is actually shown. The eval split is untouched and the seed is the same.

What I expect, and what would change my mind: I expect a small move, and if the adapter does not beat its own untuned run by more than the interval, the honest conclusion is that prompt and retrieval work is a better use of effort than a LoRA on 614 examples. I wrote that expectation down before running it."

## 6. Where does the human stay in the loop?

"At the gate, and the gate is the part I trust most because I watched it refuse things.

The harness copies the repo to a throwaway directory, runs the suite there, retrieves candidate functions from the traceback, asks the model once, validates the answer against a fixed contract, then tries candidate edits inside the sandbox. It writes nothing until a human says yes, and it re-runs the whole suite after writing, putting the line back if anything that passed now fails.

In four real attempts it wrote nothing at all, because no edit passed. It also refused a copy with no git history and a run whose first failing test was a README doctest with no candidate function. Every attempt left a run record, including the refusals, and the records are in the repo.

The limit I state rather than hide: the sandbox is a working-tree guard, not isolation. It blocks sockets through a conftest and strips credential variables, but a test that starts its own subprocess can walk past that. So it is for my own repos and synthetic fixtures, not for unfamiliar code."

## 7. Why is your line accuracy so much lower than your function accuracy?

"Because naming the place and naming the line are different problems, and I only know that because I split the metric in two.

Right function 74.1%, right line number 40.7%, quoting the line's text exactly 13.6%. When I read the wrong answers, the largest group wrote the line they would have written, the repair, instead of quoting the line as it stands. Another group copied the traceback line. Neither behaviour is visible in a single accuracy number, which is why the split is in the README rather than in a footnote."

## The two sentences to close on

"The useful output of this project is not 74%. It is that I can tell you what the number is worth: which baseline it beats, how wide its interval is, which three of six bug kinds are underpowered, and the one place where the benchmark measures a shape of bug humans do not actually produce."
