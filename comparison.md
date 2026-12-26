# Phase 5: the same model before and after training

Model Qwen/Qwen2.5-1.5B-Instruct, scored on 2026-12-26. LoRA r=16, alpha=32, 2 epochs over 614 training pairs. Greedy decoding, 320 new tokens, 3072 token sequences, the model's own chat template on both passes, the benchmark's own prompt and scorer for both.

Every case the model was asked, with the parse numbers beside the accuracy columns:

| run | cases asked | answered | parse rate | cap hits | no JSON | missing keys | top-1 function | right line number | quote copied exactly | cause category | valid JSON |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | 162 | 152 | 0.9383 | 0 | 10 | 0 | 0.5000 [0.4215, 0.5785] | 0.0000 [0.0000, 0.0247] | 0.0000 [0.0000, 0.0247] | 0.0395 [0.0182, 0.0834] | 0.9383 [0.8901, 0.9661] |
| Qwen2.5-1.5B-Instruct + LoRA adapter | 162 | 161 | 0.9938 | 0 | 1 | 0 | 0.6646 [0.5886, 0.7329] | 0.3106 [0.2442, 0.3858] | 0.2112 [0.1552, 0.2806] | 0.3913 [0.3193, 0.4684] | 0.9938 [0.9659, 0.9989] |
| Gemini 3.1 Flash Lite (reference only, different model) | 162 | 162 | 1.0000 | n/a | 0 | 0 | 0.7099 [0.6358, 0.7743] | 0.3704 [0.2998, 0.4469] | 0.1111 [0.0714, 0.1688] | 0.5494 [0.4725, 0.6240] | 1.0000 [0.9768, 1.0000] |

Cases both runs answered: 151 of 162.

| run | cases | top-1 function | right line number | quote copied exactly | cause category |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | 151 | 0.5033 [0.4245, 0.5820] | 0.0000 [0.0000, 0.0248] | 0.0000 [0.0000, 0.0248] | 0.0397 [0.0183, 0.0840] |
| Qwen2.5-1.5B-Instruct + LoRA adapter | 151 | 0.6556 [0.5768, 0.7267] | 0.3179 [0.2489, 0.3959] | 0.2252 [0.1658, 0.2981] | 0.4040 [0.3290, 0.4837] |

Accuracy is computed on answered cases only, so a reply that never became an answer is left out of the accuracy columns and counted in its own columns instead.

parse rate is answered divided by cases asked. cap hits counts the replies that ran into the 320 token limit: a reply cut there loses its JSON, which shows up in the parse numbers rather than in the accuracy columns.

95% Wilson intervals. A case counts as answered only when its reply was a complete five-key object; replies with no JSON, and replies that parsed but were missing one or more of the five keys, are counted on their own and left out of the accuracy columns, because a reply that never became an answer is not a wrong answer.

quote copied exactly means the model reproduced the pre-fix line's text character for character. It is a stricter measure than right line number and always lower: a model can pick the correct line and still write the text it would have written instead of the text that is there.

The Gemini row is reference only. It is a different model on different weights, from results_own_repos.md (gemini-3.1-flash-lite, 17 December 2026, the same 162 cases and the same prompt). Never subtract it from anything: the training effect is the adapter row minus the untuned row, and nothing else.
