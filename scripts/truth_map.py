"""Make the CD map from three pairs of a 0° and a 90° scan, from a checkout.

Every scan map is one .npz made from the stripe results (docs/truth-map-handoff.md).
    python scripts/truth_map.py --pair maps\\0deg-1.npz maps\\90deg-1.npz --pair maps\\0deg-2.npz maps\\90deg-2.npz --pair maps\\0deg-3.npz maps\\90deg-3.npz --output D:\\ACTIS\\truth-map

Only the raw method, the 90° scans known to turn back by numpy.rot90(..., 1), searched 1 mm around.
    python scripts/truth_map.py --pair ... --output trial --method raw --turn ccw --reach-um 1000
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from actis.truthmap import main

if __name__ == "__main__":
    raise SystemExit(main())
