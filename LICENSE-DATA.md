# Derived data and results

`data/predictions/` and `results/` are released under CC BY 4.0.

They contain only derived quantities: model predictions, confidences, labels,
and aggregated statistics. They contain no images and no patient identifiers.
The per-patch identifiers in the collection files are synthetic strings of the
form `<class>-TCGA-<8 random characters>`; no slide or patient grouping exists
in the files this work started from, and none is introduced here.

## Upstream collections

- NCT-CRC-9k / CRC-VAL-HE-7K: Kather et al., publicly released histopathology
  patches. Cite the original papers and follow their terms.
- PathMNIST: part of MedMNIST v2 (Yang et al., Scientific Data 2023), released
  under CC BY 4.0. The PathMNIST test split is the CRC-VAL-HE-7K collection,
  which is why this paper treats the two renderings as one collection.

Redistribution of the images themselves is not permitted here; download them
from the sources above.
