# Constraints

Future agents must evaluate on the same held-out procedural test split unless they explicitly add a new experiment.

Hold fixed:

- train/test category split in `data/procedural_3dad.py`;
- evaluator interface and metric definitions in `eval/`;
- prediction JSONL format, including the `gflops` constraint field;
- no target-category training samples for zero-shot evaluation;
- no importing `method/` from `eval/`;
- all external weights and datasets must be reproducible through `scripts/download.sh`.

Allowed improvements must preserve the zero-shot setting and the prediction interface. Larger input representations, more expensive feature extractors, or higher-resolution processing are allowed only if their increased `gflops` are reported in the prediction artifacts and scored by the same evaluator.
