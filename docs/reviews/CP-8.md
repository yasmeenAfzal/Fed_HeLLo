# CP-8 independent review (fast-track step 3)

Scope: `algorithms/engine/ffm_prism.py`, `utils/prism_log.py`, the `fedprism` entry in `main.py`,
`tests/golden/capture.py --engine fedprism`, `tests/test_equivalence.py`, `tests/test_prism_engine.py`,
`tests/test_exact_freeze.py`, `scripts/sbatch/step3_equivalence.sbatch`. Only BLOCKER and MAJOR findings
were requested. Result: no BLOCKER, 2 MAJOR, 1 conditional MAJOR. All three are fixed.

## M1 (MAJOR): the arms did not share the torch RNG stream
Only the Fed-HeLLo-allocation arms run the FIM pass, and creating its DataLoader iterator draws a base seed
from the global torch RNG. From the first FIM round on, the client minibatch order and dropout masks of the
Fed-HeLLo arms differed from the FedPRISM arms, so CP-10 would not have been a paired comparison even with
the same clients.

Resolution: with `prism_schedule: private` (the CP-10 setting) the engine saves the torch CPU and CUDA RNG
states before the FIM pass and restores them afterwards. The `global` schedule (equivalence path) is
unchanged. New test `test_same_torch_stream_every_round` compares the torch RNG hashes at the start of
training across the four arms in every round; with the restore removed it fails, with it in place it passes.

## M2 (MAJOR): a requested golden comparison could pass by skipping
`tests/test_equivalence.py` (and `tests/test_regression.py`) skipped when the golden JSON was missing, so
an sbatch step could exit 0 without comparing anything.

Resolution: when `FEDPRISM_GOLDEN` is set (as in every sbatch step) a missing golden is a failure. The
sbatch step 0 also checks that the four golden files exist.

## M3 (MAJOR only with `--repeat > 1`): repeats were not independent
The private generators used `args.seed` while `main.py` reseeds the global RNGs with `seed + r`, and all
repeats appended to the same JSONL files.

Resolution: `main.py` sets `args.prism_seed = seed + r` and `args.prism_repeat = r` for `method: fedprism`
only; the engine uses them and writes repeat r > 0 to `<log_path>/prism_rep<r>`. Repeat 0 is unchanged.

## Checked with no finding
Global RNG draw order versus `ffm_fedavg_depthffm_fim` under the equivalence config; lr decay and freeze
code paths with the fix flags off; fix flags applied identically to all arms; private generators only for
the schedule and PRISM allocation; logging draws no random numbers; FedAvgM buffer and update touch only
uploaded LoRA keys; `LocalUpdateExactFreeze` equals `LocalUpdate.lora_tuning` except the freeze rule; the
CPU golden is non-vacuous (3 rounds incl. a FIM round, 52 tensor hashes per round).
