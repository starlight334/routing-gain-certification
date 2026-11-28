# -*- coding: utf-8 -*-
"""Can we recover slide / patient identity from the sealed feature caches?

The bootstrap in the paper resamples *cases* within a cell.  If the caches carry
file names we can group cases into slides (and, for CRC-VAL, into patients) and
resample clusters instead.  This script only inspects the `names` array; it does
not change any number used in the paper.
"""
import io
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
CK = Path(r"C:\Users\16948\Documents\医学教育\histotutor\checkpoints")
CACHES = {
    "crcval": CK / "crcval_110d_cache.npz",
    "nct9000": CK / "nct_110d_9000_cache.npz",
    "pm7180": CK / "pathmnist_110d_cache.npz",
}
OUT = HERE / "results_slide_ids.json"

# NCT-CRC-9k / CRC-VAL file names look like
#   .../NCT-CRC-HE-100K/NORM/NORM-TCGA-AKJN-BBR6-01Z-00-DX1-....tif
#   .../CRC-VAL-HE-7K/ADI/ADI-TCGA-KM9T-01Z-00-DX1-....tif
TCGA = re.compile(r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})")

out = {"caches": {}}
for key, path in CACHES.items():
    z = np.load(path, allow_pickle=True)
    rec = {"path": str(path), "keys": sorted(z.files)}
    if "names" in z.files:
        names = z["names"]
        rec["names_dtype"] = str(names.dtype)
        rec["n_names"] = int(names.shape[0])
        ex = [str(x) for x in names[:3]]
        rec["examples"] = ex
        ids = []
        for x in names:
            m = TCGA.search(str(x))
            if m:
                ids.append(m.group(1))
            else:
                ids.append(str(x).split("/")[-1].rsplit("-", 1)[0])
        c = Counter(ids)
        rec["n_groups_by_tcga_or_fallback"] = len(c)
        rec["group_sizes_top10"] = sorted(c.values(), reverse=True)[:10]
        rec["frac_tcga_matched"] = round(
            sum(1 for x in names if TCGA.search(str(x))) / len(names), 4)
        rec["n_tcga_ids"] = len({m.group(1) for x in names for m in [TCGA.search(str(x))] if m})
    else:
        rec["names_present"] = False
    rec["n_rows"] = int(z[z.files[0]].shape[0]) if z.files else 0
    out["caches"][key] = rec

io.open(OUT, "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=2))
print(json.dumps(out, ensure_ascii=False, indent=2))
