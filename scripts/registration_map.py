"""Map where every hole lies against the design grid, from a stripe run.

Each segment on its own, in its own pixels.
    python scripts/registration_map.py D:\\ACTIS\\scan-all --output D:\\ACTIS\\registration

All segments on one map, every page where the stage put it.
    python scripts/registration_map.py D:\\ACTIS\\scan-all --output D:\\ACTIS\\registration --placement D:\\ACTIS\\scan-pages.csv

Only the model fit, a 142 nm design pitch, zero error at one point.
    python scripts/registration_map.py D:\\ACTIS\\scan-all --output D:\\ACTIS\\registration --method model --pitch-nm 142 --origin-um 1250 3400
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from actis.registration import main

if __name__ == "__main__":
    raise SystemExit(main())
