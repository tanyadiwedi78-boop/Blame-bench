# Phase 5 training guide

On December 26, 2026, the Qwen adapter correctly named the function on **0.6556** of the 151 cases both Qwen runs answered, up from **0.5033** before training. The paired confidence intervals overlap slightly, so this is an observed gain, not yet a significance claim. The adapter also identified lines and copied evidence that the base model missed.

## What the model learns

Blame-bench gives the model a failing Python test and its traceback, plus five candidate functions from one module. The answer is a JSON object with five fields: `suspect_function`, `evidence_line`, `cause_category`, `change_type`, and `confidence`. The evidence field contains the line number and the text as shown in the source. The model locates a bug; it does not write a patch or run tests.

The benchmark has 780 injected cases from boltons, toolz, tabulate, and Blamegate-agent. A case is kept when the original code passes its tests and a mutation makes a test fail. The split uses seed 42 and groups by function: 618 train cases and 162 held-out eval cases, with no function on both sides. Four train cases were dropped because the visible line did not change, leaving 614 prompt-and-answer pairs. Eval cases are never used to train the adapter.

## What ran on Kaggle

[`phase5/kaggle_cell.py`](../phase5/kaggle_cell.py) runs on one T4. Qwen2.5-1.5B-Instruct is small enough for this setup with its base weights loaded in 4-bit. LoRA leaves those weights frozen and trains a small set of added weights, so the same base model can be measured with and without the adapter.

| Setting | Value |
| --- | --- |
| Base model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Base weights | 4-bit NF4 with double quantization, FP16 compute |
| LoRA | Rank 16, alpha 32, dropout 0.05; attention projections `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Training | 2 epochs, 614 pairs, learning rate `2e-4`, batch size 1 with 8 gradient accumulation steps |
| Sequence and generation limits | 3072 sequence tokens; at most 320 new tokens per eval reply |
| Evaluation | Greedy decoding; the same Qwen chat template, benchmark prompt, and scorer before and after training |

The cell scores untuned Qwen first, frees it, and loads a fresh copy for training. It masks prompt tokens out of the training loss, so the loss is on the answer. Then it scores the adapter on the same eval cases in the same order. The base weights, prompt, and decoding stay fixed for the Qwen comparison.

## Results

The tables are from the committed [`comparison.md`](../comparison.md). Brackets contain 95% Wilson intervals. The first table shows coverage over all 162 cases asked. The four accuracy columns score only answered cases; no-JSON and missing-key replies count against coverage, not as wrong answers in those four columns. A valid JSON reply contains all five required keys. The exact quote metric requires a correct line number and matching source text after trimming outer whitespace.

### All cases asked

| run | cases asked | answered | parse rate | cap hits | no JSON | missing keys | top-1 function | right line number | quote copied exactly | cause category | valid JSON |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | 162 | 152 | 0.9383 | 0 | 10 | 0 | 0.5000 [0.4215, 0.5785] | 0.0000 [0.0000, 0.0247] | 0.0000 [0.0000, 0.0247] | 0.0395 [0.0182, 0.0834] | 0.9383 [0.8901, 0.9661] |
| Qwen2.5-1.5B-Instruct + LoRA adapter | 162 | 161 | 0.9938 | 0 | 1 | 0 | 0.6646 [0.5886, 0.7329] | 0.3106 [0.2442, 0.3858] | 0.2112 [0.1552, 0.2806] | 0.3913 [0.3193, 0.4684] | 0.9938 [0.9659, 0.9989] |
| Gemini 3.1 Flash Lite (reference only, different model) | 162 | 162 | 1.0000 | n/a | 0 | 0 | 0.7099 [0.6358, 0.7743] | 0.3704 [0.2998, 0.4469] | 0.1111 [0.0714, 0.1688] | 0.5494 [0.4725, 0.6240] | 1.0000 [0.9768, 1.0000] |

### Cases both Qwen runs answered (151 of 162)

| run | cases | top-1 function | right line number | quote copied exactly | cause category |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | 151 | 0.5033 [0.4245, 0.5820] | 0.0000 [0.0000, 0.0248] | 0.0000 [0.0000, 0.0248] | 0.0397 [0.0183, 0.0840] |
| Qwen2.5-1.5B-Instruct + LoRA adapter | 151 | 0.6556 [0.5768, 0.7267] | 0.3179 [0.2489, 0.3959] | 0.2252 [0.1658, 0.2981] | 0.4040 [0.3290, 0.4837] |

## What the results do and do not show

- **Use the paired table for the training comparison.** Both rows use the same 151 cases. For top-1 function, the untuned interval ends at 0.5820 and the adapter interval starts at 0.5768. Run a paired exact test on per-case correctness before calling that improvement significant. The Wilson intervals describe each row, not the difference between rows.
- **Line and quote improved from zero on answered pairs.** Untuned Qwen did not get a line number or quote right on the paired cases, so all paired wins on those metrics were in the adapter's favor. Cause category rose from 0.0397 to 0.4040 with non-overlapping intervals, but the base did get some categories right. An answer can parse and still put invalid content in `evidence_line`. The table does not say how much of the line and quote gain is better evidence formatting versus better localization. Whole-reply parse failures cannot explain the zeros on the paired set because those replies were excluded.
- **Gemini is a reference, not part of the paired test.** Its values cover the full eval set, including cases Qwen did not answer. Do not call a difference from Gemini a training gain. The LFM cell is a separate experiment, not a measured row in this guide.
- **This is an attribution benchmark on injected bugs.** The module is already given. The result does not show that the adapter can search a whole repo, diagnose historical bugs, write correct patches, or that its confidence is calibrated.

## The LFM2.5 row (cell D, not run yet)

[`phase5/kaggle_cell_lfm2_lora.py`](../phase5/kaggle_cell_lfm2_lora.py) is the same experiment on `LiquidAI/LFM2.5-2.6B`: the same 614 pairs, the same 162 eval cases, the same prompt, the same scorer, the same twelve columns, and a paired row over the cases both LFM2.5 passes answered.

- Base weights 4-bit NF4 with double quantization, FP16 compute. LoRA r=16, alpha=32, dropout 0.05 on `q_proj`, `k_proj`, `v_proj` and `out_proj` of the 8 attention layers; 2 epochs, learning rate 2e-4, batch 1 with 8 gradient accumulation steps.
- Sequence cap 3072, the Qwen run's cap: with LFM2.5's tokenizer the longest eval prompt is 2,978 tokens and the longest training prompt 3,045.
- Reply budget 1024 new tokens, not Qwen's 320, because LFM2.5 opens every answer with a think block. The report prints the cap and counts the replies that hit it.
- Needs transformers 5 or newer. On 4.x the model loads but drops its own `rope_parameters`, so the position encoding falls back to 1e6 with no error.
- A preflight runs one training step and one reply before the long work starts, and prints `PREFLIGHT PASSED` or `PREFLIGHT FAILED`.
- No number yet: the cell has not run on a GPU.

## Reproduce the run

1. From the repo root in PowerShell on Python 3.10 or newer, regenerate the split and pairs. The generated `data/pairs.jsonl` should match the committed [`pairs.jsonl`](../pairs.jsonl).

   ```powershell
   py -m blamebench.cli split --cases cases/cases_own_repos.jsonl --seed 42 `
     --train-out data/train_own.jsonl --eval-out data/eval_own.jsonl `
     --report data/split_report_own.txt
   py -m blamebench.cli make-trainset --cases data/train_own.jsonl --out data/pairs.jsonl
   ```

2. Upload `data/pairs.jsonl` and `data/eval_own.jsonl` together as a Kaggle dataset and attach it to a notebook. Use only the intended input files: the cell searches `/kaggle/input` by filename. Set Accelerator to **GPU T4 x1**, turn Internet on, and run [`phase5/kaggle_cell.py`](../phase5/kaggle_cell.py) as a single notebook cell. No Gemini API key is needed for the Qwen run. The cell checks the case and pair counts and checks the first eval prompt against the benchmark before loading the model.
3. Download `comparison.md`, `answers_untuned.jsonl`, and `answers_tuned.jsonl` from `/kaggle/working`. Save the `blamebench-lora/` output if you want to reuse the adapter. The answers log includes a row for every case asked, with its parse status and metric flags. Keep both answer files for the paired test. The repo has the run table, but it does not currently include the Qwen answer logs. The cell generates the Qwen comparison; the Gemini reference shown above is a separate result, not a third notebook pass.
4. Save the notebook log with the package versions and GPU details. The cell does not pin every dependency or the model revision, so these steps reproduce the procedure, not a guarantee of identical numbers on a later runtime.
