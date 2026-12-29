# Fixed-prefix numerical checks

The first KAT speculative pilot diverged from greedy at index 11 on the logic case with MTP and at index 7 on the copy case with hybrid. This probe compares the full target vocabulary at these decisions and the next forced step. It never advances with a changed answer. The two original greedy prefixes, one alternate token per case and their prompts come from the pilot’s records.

Run in an authorized idle benchmark window with the original engine and KAT model. The final argument gives a soft wall-clock budget in seconds including load. The program checks before each new context and each trial. It cannot interrupt an in-progress model load, so keep the outer monitoring and recovery mechanism in place. Exit 3 indicates a partial result. Input and output paths are caller-supplied.

Set `ENGINE_SRC` to the absolute assembled engine path and run from the repository root with the matching shared libraries in `bin`.

```sh
export LD_LIBRARY_PATH="$PWD/bin" KETTLE_TWOSTAGE_HEAD=0 KETTLE_MMID_PAD2=1 KETTLE_MMID_BLOCK2=1
unset KETTLE_UK126_MAP KETTLE_UK126_E8
D=engine/uk126/spec2/drift
python3 -B "$D/prepare.py" r03/baseOff.jsonl | cmp - "$D/cases.tsv"
bash "$D/build.sh" "$ENGINE_SRC" bin
mkdir -p r05
"$D/drift_probe" "$MODEL" "$D/cases.tsv" r05/drift.ndjson 4 150
python3 -B "$D/report.py" r05/drift.ndjson
```

| Mode | Forced schedule |
|---|---|
| original | Single-token steps, zero recurrent rollback slots, normal output |
| serial3 | Same with three rollback slots |
| serial3_nextn | Same with unmasked NextN hidden rows requested |
| futureA | Same serial prefix. At focus, process anchor plus three original future inputs, discard those three, then process the next original token |
| futureB | As futureA except all three future IDs are deliberately changed before discard |
| bulk4 | Four-token blocks from the start with three slots and NextN rows |
| final4 | Single-token steps until the final four inputs, then one block of four |
| bulk4_rs0 | Four-token blocks from the start with zero rollback slots and normal output |
| bulk2 | Two-token blocks from the start with three slots and NextN rows |

All runs use full logits and fixed input IDs. The target is the only model executing forward passes. No MTP logits, adaptive decisions or server memory pressure are required. Each trial clears target memory. Output includes winner, runner-up, their margin, original control ID and score difference to the alternate ID. A positive signed score favors the original. A negative score favors the alternate.

Compare futureA with futureB at the focus and after rollback to test sensitivity to discarded token values. Compare futureA with serial3_nextn after rollback to test sensitivity to changing batch shape and invoking rollback together. This second comparison alone cannot attribute differences to a rollback defect. A top-ID switch under bulk4_rs0 reproduces drift without a speculative algorithm, rejected drafts or recurrent rollback. The tests bound the specific observed cases and cannot certify general causal isolation.
