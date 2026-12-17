# Phase 5: the fine-tune is compared with its own base model

The first design compared the fine-tuned adapter against the Gemini number at the top of the README. That comparison cannot answer the question the phase asks. Gemini and Qwen2.5-1.5B are different models on different weights, so a gap between them could come from the training or from the base model being different, and nothing in the run separates the two. This phase now compares one model with itself.

## What the notebook does, in order

1. Score the exact untuned `Qwen/Qwen2.5-1.5B-Instruct` on the 162 eval cases, with the benchmark's own prompt, its own visible inputs, greedy decoding, and its own scorer.
2. Train the LoRA: r=16, alpha=32, dropout 0.05 on the attention projections, 2 epochs over the 614 pairs built from the train split only, learning rate 2e-4, effective batch 8.
3. Score the adapter on the same 162 cases, same prompt, same decoding, same scorer.
4. Write one comparison table, plus the raw answers of both runs so the pairing can be checked.

Gemini is not in that table. It stays in the README as a reference row for a second model doing the same task, labelled as a different model. Its 0.7407 is not a before and after for this adapter.

## Three things the table has to show to be honest

- **Answered counts and parse failures, per run.** A reply that never parsed is not a wrong answer, so it is counted on its own line and left out of the accuracy denominators, with the denominator printed.
- **A paired version over cases both runs answered.** If the adapter parses more cases than its base model, comparing each run's accuracy over its own answered subset compares two different subsets. The paired row removes that.
- **95% intervals.** Wilson intervals, the same method as the rest of the results pages. On 162 cases an interval is about 0.13 wide, so a small improvement is not a result.

## What the notebook checks before it spends GPU time

- The prompt for the first eval case hashes to the prompt the benchmark sends. If the template has drifted, the run stops, because a different question is not comparable.
- The eval file has exactly 162 cases.
- The trainset is exactly 614 pairs, whether they are read from `pairs.jsonl` or rebuilt from `data/train_own.jsonl`, where the same 618 cases give 614 pairs and 4 refusals.
- Both runs print how many prompts had to be cut for length. The limit is 4096 tokens, above the longest prompt in the set, and if a prompt ever does run over, the cut keeps the candidate functions rather than the rules block.

All three are recomputed inside the notebook from the uploaded files, not taken on trust.

## What could still go wrong

The untuned model may answer with prose before its JSON. `parse_answer` accepts a fenced block or a bare object anywhere in the reply and rejects everything else, which is the same leniency the API path uses, so both runs are scored the same way. If more than half of either run fails to parse, the notebook prints a warning and writes the raw replies next to the table; that would be a finding about the harness or the prompt, not a fine-tuning result.

Free-tier GPU time is the other limit. Both scoring passes and the training run take about an hour on a T4, so the notebook writes answers per case and the adapter to `/kaggle/working` as it goes.

## The number does not exist yet

No fine-tuned number is quoted anywhere in this repo until the notebook has run and produced `comparison.md`. Until then the README says the run is pending, which is the true state.
