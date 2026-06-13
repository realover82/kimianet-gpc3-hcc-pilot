#!/usr/bin/env python3
"""
Create matched TCGA-LIHC GDC manifests for:
  1) Diagnostic Slide / Slide Image / SVS
  2) RNA-Seq / Gene Expression Quantification / augmented STAR gene counts TSV

The script does not download large data. It writes manifests and a case matching CSV.
"""

import csv
import json
import time
import urllib.error
import urllib.request
from pathlib import Path


GDC = "https://api.gdc.cancer.gov"
OUT = Path(__file__).resolve().parent
PROJECT = "TCGA-LIHC"
N_CASES = 10
MIN_SVS_SIZE = 20 * 1024 * 1024
MAX_SVS_SIZE = 600 * 1024 * 1024


def post_json(endpoint, payload, retries=4):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{GDC}/{endpoint}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError) as exc:
            last_err = exc
            time.sleep(attempt * 3)
    raise RuntimeError(f"GDC API request failed after {retries} attempts: {last_err}")


def query_files(filters, fields, size=5000):
    payload = {
        "filters": filters,
        "fields": ",".join(fields),
        "format": "JSON",
        "size": size,
        "sort": "file_size:asc",
    }
    data = post_json("files", payload)
    return data["data"]["hits"]


def op(op_name, content):
    return {"op": op_name, "content": content}


def prop(name, value):
    return {"field": name, "value": value}


def and_(*items):
    return op("and", list(items))


def in_filter(field, values):
    return op("in", prop(field, values))


def range_filter(field, gte=None, lte=None):
    value = {}
    if gte is not None:
        value["gte"] = gte
    if lte is not None:
        value["lte"] = lte
    return op("range", prop(field, value))


COMMON_FIELDS = [
    "file_id",
    "file_name",
    "file_size",
    "data_category",
    "data_type",
    "experimental_strategy",
    "workflow_type",
    "cases.case_id",
    "cases.submitter_id",
    "cases.samples.sample_type",
]


def first_case_submitter(hit):
    cases = hit.get("cases") or []
    if not cases:
        return ""
    return cases[0].get("submitter_id", "")


def first_case_id(hit):
    cases = hit.get("cases") or []
    if not cases:
        return ""
    return cases[0].get("case_id", "")


def pick_by_case(hits):
    by_case = {}
    for hit in hits:
        sid = first_case_submitter(hit)
        if not sid:
            continue
        # Keep the smallest acceptable file for each case to reduce first download size.
        if sid not in by_case or hit.get("file_size", 0) < by_case[sid].get("file_size", 0):
            by_case[sid] = hit
    return by_case


def write_manifest(path, hits):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["id", "filename", "md5", "size", "state"])
        for h in hits:
            writer.writerow([
                h["file_id"],
                h.get("file_name", ""),
                h.get("md5sum", ""),
                h.get("file_size", ""),
                h.get("state", "submitted"),
            ])


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    svs_filters = and_(
        in_filter("cases.project.project_id", [PROJECT]),
        in_filter("files.data_category", ["Biospecimen"]),
        in_filter("files.data_type", ["Slide Image"]),
        in_filter("files.experimental_strategy", ["Diagnostic Slide"]),
        in_filter("files.data_format", ["SVS"]),
        in_filter("files.access", ["open"]),
        range_filter("files.file_size", gte=MIN_SVS_SIZE, lte=MAX_SVS_SIZE),
    )
    rnaseq_filters = and_(
        in_filter("cases.project.project_id", [PROJECT]),
        in_filter("files.data_category", ["Transcriptome Profiling"]),
        in_filter("files.data_type", ["Gene Expression Quantification"]),
        in_filter("files.experimental_strategy", ["RNA-Seq"]),
        in_filter("files.data_format", ["TSV"]),
        in_filter("files.access", ["open"]),
    )

    print("Querying diagnostic slide SVS files...")
    svs_hits = query_files(svs_filters, COMMON_FIELDS + ["md5sum", "state"], size=2000)
    print(f"  SVS candidate files: {len(svs_hits)}")

    print("Querying STAR-Counts RNA-seq files...")
    rna_hits = query_files(rnaseq_filters, COMMON_FIELDS + ["md5sum", "state"], size=3000)
    print(f"  RNA-seq candidate files: {len(rna_hits)}")

    svs_by_case = pick_by_case(svs_hits)
    rna_by_case = pick_by_case(rna_hits)
    common_cases = [
        case for case in set(svs_by_case) & set(rna_by_case)
        if MIN_SVS_SIZE <= svs_by_case[case].get("file_size", 0) <= MAX_SVS_SIZE
    ]
    common_cases = sorted(common_cases, key=lambda c: svs_by_case[c].get("file_size", 0))
    selected_cases = common_cases[:N_CASES]

    if len(selected_cases) < N_CASES:
        print(f"WARNING: only {len(selected_cases)} matched cases found with current size filters.")

    selected_svs = [svs_by_case[c] for c in selected_cases]
    selected_rna = [rna_by_case[c] for c in selected_cases]

    rows = []
    for case in selected_cases:
        svs = svs_by_case[case]
        rna = rna_by_case[case]
        rows.append({
            "case_submitter_id": case,
            "case_id": first_case_id(svs),
            "svs_file_id": svs["file_id"],
            "svs_file_name": svs.get("file_name", ""),
            "svs_size_mb": round(svs.get("file_size", 0) / 1024 / 1024, 2),
            "rna_file_id": rna["file_id"],
            "rna_file_name": rna.get("file_name", ""),
            "rna_size_mb": round(rna.get("file_size", 0) / 1024 / 1024, 2),
        })

    if rows:
        write_manifest(OUT / "tcga_lihc_10_svs_manifest.txt", selected_svs)
        write_manifest(OUT / "tcga_lihc_10_augmented_star_counts_manifest.txt", selected_rna)
        write_manifest(OUT / "tcga_lihc_10_combined_manifest.txt", selected_svs + selected_rna)
        write_csv(OUT / "tcga_lihc_10_case_matching.csv", rows)

    summary = {
        "project": PROJECT,
        "requested_cases": N_CASES,
        "selected_cases": len(selected_cases),
        "svs_candidates": len(svs_hits),
        "rna_candidates": len(rna_hits),
        "svs_size_filter_mb": [MIN_SVS_SIZE // 1024 // 1024, MAX_SVS_SIZE // 1024 // 1024],
        "outputs": [
            "tcga_lihc_10_svs_manifest.txt",
            "tcga_lihc_10_augmented_star_counts_manifest.txt",
            "tcga_lihc_10_combined_manifest.txt",
            "tcga_lihc_10_case_matching.csv",
        ],
    }
    (OUT / "tcga_lihc_manifest_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
