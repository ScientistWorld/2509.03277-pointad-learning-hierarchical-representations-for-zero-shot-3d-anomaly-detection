# Constraints

Future agents must evaluate on the same held-out procedural test split unless they explicitly add a new experiment.

Hold fixed:

- train/test category split in `data/procedural_3dad.py`;
- evaluator interface and metric definitions in `eval/`;
- prediction JSONL format;
- no target-category training samples for zero-shot evaluation;
- no importing `method/` from `eval/`;
- parameter-count reporting for all trainable method parameters.

Allowed improvements include better prompt initialization, better view handling, better geometry aggregation, or stronger frozen encoders if their trainable parameter count is reported and external weights are made reproducible via `scripts/download.sh`.
