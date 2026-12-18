"""Generate 3x more auxiliary (train-category) samples with the gym's own
generator (different seed), and write a training manifest that holds the
original 48 auxiliary samples plus the 144 new ones (4x data in total).
Run from the sandbox root. Test categories are untouched."""
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, ".")
from data.procedural_3dad import DatasetSpec, build_dataset  # noqa: E402

extra = Path("data/aux_extra_s8")
spec = DatasetSpec(train_per_category=72, test_per_category=0, seed=8)
build_dataset(extra, spec)

base = json.loads(Path("data/procedural_3dad/manifest.json").read_text())
ext = json.loads((extra / "manifest.json").read_text())
samples = [dict(s, file=f"../procedural_3dad/{s['file']}") for s in base["samples"] if s["split"] == "train"]
samples += [dict(s, id="x8_" + s["id"], file=f"../aux_extra_s8/{s['file']}") for s in ext["samples"] if s["split"] == "train"]
out = Path("data/aux_4x")
out.mkdir(parents=True, exist_ok=True)
(out / "manifest.json").write_text(json.dumps({"spec": asdict(spec), "samples": samples}, indent=1))
print(f"aux_4x: {len(samples)} training samples")
