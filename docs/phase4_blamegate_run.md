# Phase 4: Blamegate on a red build

Run from a copy of Blamegate-agent (`/tmp/p1/p4/gate`, repo untouched and still frozen), against copies of a real repo with one line broken by the injector. Model `gemini-3.1-flash-lite`, date 17 December 2026. Run records are in `docs/phase4_runs/`.

## What the loop did, in order

Every attempt went through the whole loop: the working-tree guard, the suite in a throwaway copy, the first failing test, candidate functions from the traceback frames, the brain call, validation against `contract/v1.json`, candidate edits built from `change_type`, each edit tried in the sandbox, then a run record under `runs/`. Nothing was written to any repo: every attempt ended before approval because no edit passed.

The guard also did its job on the way in: it refused a copy with no git history (`refused: the working tree is dirty`), and refused a run where the first failing test was a README doctest with no candidate function (`no candidate function for README.md::README.md`). Both records are kept as evidence.

## Results: four attempts, no red to green

| case | true kind | what the model named | candidates tried | outcome |
| --- | --- | --- | --- | --- |
| boltons/cacheutils.py::cached | wrong_variable | remove_return / None | 1 | stopped: no candidate edit passed the tests |
| boltons/dictutils.py::subdict | swap_operator | swap_operator / change_operator | 1 | stopped: no candidate edit passed the tests |
| boltons/formatutils.py::get_format_args | flip_comparison | wrong_constant / change_constant | 0 | stopped: the answer did not pass validation |
| boltons/formatutils.py::infer_positional_format_args | wrong_constant | wrong_constant / change_constant | 3 | stopped: no candidate edit passed the tests |

Two different failure modes, and they are not the same bug:

1. Wrong change type, so the wrong family of edits was generated: cacheutils named `remove_return` where the mutation was `wrong_variable`, and get_format_args named `wrong_constant` where it was `flip_comparison`. In that second case the answer did not even pass validation.
2. Right change type, but the generated edit did not restore the line: subdict was correctly named `swap_operator` and infer_positional_format_args was correctly named `wrong_constant`, and still no candidate edit passed. The generator only tried 1 and 3 edits, so the search is thin, not exhaustive.

## What this does and does not show

It shows the harness works end to end: guard, red state, retrieval, one prompt, contract validation, sandboxed edit attempts, a run record per attempt, and a gate that wrote nothing because nothing passed.

It does not show a repair on a real historical bug. These failures are synthetic mutations of real code in a third-party repo (boltons), not a fix reverted from her own history, and no run reached red to green. Phase 6 is where a real reverted fix commit gets used.

One consequence worth stating plainly: the repair step inherits the attribution error. When the model names the wrong change type, the candidate generator cannot recover, because it only builds edits for the change type it was given. That is the mechanism that makes Phase 2 and 3 numbers matter for Phase 4, rather than being a separate scoreboard.
