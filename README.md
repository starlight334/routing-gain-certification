# Certifying routing gain under partial identification

Code and derived data for the manuscript

> **Certifying Routing Gain under Partial Identification: Sharp Intervals,
> Finite-Label Audits, and a Linear-Program Lower Bound**

The paper studies a rule that switches cases from a base model to a second
model when the two predictions disagree. It gives the sharp identification
interval for the gain of a fixed rule, finite-label audits that keep nominal
coverage, and a linear-program lower bound on the width of any procedure.

## What is in this repository

| path | content |
|---|---|
| `code/` | every script that produces a number, a table or a figure in the paper |
| `data/predictions/` | the three prediction caches used in the paper (out-of-fold predictions, confidences, labels) |
| `results/` | the JSON files that the manuscript numbers are read from |
| `paper/manuscript.md` | the manuscript source that the PDF was built from |
| `REPRODUCE.md` | which script produces which table, and the commands |
| `CROSSWALK.md` | table or figure -> script -> output file |
| `manifest.json` | SHA-256 of every file in this repository |

## What is NOT here

Raw pathology images. The paper uses two public collections, NCT-CRC-9k and
CRC-VAL-HE-7K (the latter also through its PathMNIST rendering). Both are
third-party benchmarks with their own terms; download them from the original
sources (see `LICENSE-DATA.md`). Everything in this repository is derived:
predictions, confidences, labels and aggregated results.

No patient identifiers are present anywhere in this repository, because none
were available in the source caches either: the collection files carry only
per-patch synthetic names.

## Setup

```
py -3 -m pip install -r requirements.txt      # Windows launcher; use python3 elsewhere
```

Every script has one line near the top that points at the prediction caches.
Change it to `data/predictions/` before running (see `REPRODUCE.md`, step 0).

## Licence

- Code: MIT (`LICENSE`)
- Derived data and results in this repository: CC BY 4.0 (`LICENSE-DATA.md`)
- Upstream collections: their own terms, not covered here

## Citation

If you use this code, please cite the preprint (see `CITATION.cff`).
