# TCGA-LIHC 10-case download manifests

Created for a first WSI + GPC3 bulk RNA-seq pilot.

## Files

- `tcga_lihc_10_case_matching.csv`
  - 10 matched TCGA-LIHC cases.
  - Each row links one diagnostic H&E SVS slide with one RNA-seq augmented STAR gene counts TSV.
- `tcga_lihc_10_svs_manifest.txt`
  - Diagnostic Slide / Slide Image / SVS only.
- `tcga_lihc_10_augmented_star_counts_manifest.txt`
  - RNA-Seq / Gene Expression Quantification TSV only.
- `tcga_lihc_10_combined_manifest.txt`
  - SVS + RNA TSV together.
- `tcga_lihc_manifest_summary.json`
  - Query summary.
- `make_tcga_lihc_manifest.py`
  - Re-runnable GDC API script.

## Recommended first download

Use the combined manifest:

```bash
gdc-client download -m tcga_lihc_10_combined_manifest.txt
```

Expected combined file size is about 1.91 GB.

If the WSI download is too heavy, download RNA first:

```bash
gdc-client download -m tcga_lihc_10_augmented_star_counts_manifest.txt
```

Then download the SVS slides:

```bash
gdc-client download -m tcga_lihc_10_svs_manifest.txt
```

## Analysis meaning

These TCGA files are not spatial transcriptomics.

Use them for:

- slide-level GPC3-high vs GPC3-low classification
- slide-level GPC3 expression regression
- KimiaNet feature extraction from WSI patches

Do not describe this as Xenium-style spatial GPC3 correlation.
TCGA RNA-seq is bulk sample-level expression.

## Current selected SVS size range

The script locally selected matched cases with SVS files between 20 MB and 600 MB, then picked the smallest matched cases first.

