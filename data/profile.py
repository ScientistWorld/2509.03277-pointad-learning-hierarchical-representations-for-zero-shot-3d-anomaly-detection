"""Generation/rendering settings of the procedural substitute data.

The settings live in ``data/profile.json`` (tracked). ``P3DAD_PROFILE`` may
point to another JSON file (used by the maintainers' calibration sweep). Keys:

* ``points``               points per cloud
* ``defect_size_scale``    multiplier on defect extents
* ``defect_amp_scale``     multiplier on defect depths / heights
* ``jitter``               std of the sensor jitter (world units, objects have unit max-radius)
* ``render``               overrides of ``data.render.RenderConfig`` fields
"""

from __future__ import annotations

import json
import os
from pathlib import Path

DEFAULT_PROFILE = Path(__file__).with_name("profile.json")


def load_profile() -> dict:
    path = Path(os.environ.get("P3DAD_PROFILE", str(DEFAULT_PROFILE)))
    if not path.exists():
        return {}
    return json.loads(path.read_text())


PROFILE = load_profile()
