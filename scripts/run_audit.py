"""CLI runner for Tahap 1: Dataset Audit."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.loader import load_dataset
from src.data.validator import audit_dataset


def main() -> None:
    df, path = load_dataset()
    report = audit_dataset(df, path)

    print(f"=== LAPORAN AUDIT DATASET (TAHAP 1) ===")
    print(f"File       : {report.file_name} ({path})")
    print(f"Dimensi    : {report.n_rows} baris x {report.n_cols} kolom")
    print(f"Duplikasi  : {report.duplicate_rows} baris")
    print("\n--- Kolom & Tipe Data & Missing Values ---")
    for col in report.columns:
        print(f"  - {col}: dtype={report.dtypes[col]}, missing={report.missing_values[col]}")

    print("\n--- Ringkasan Numerik ---")
    for col, stats in report.numeric_summary.items():
        print(
            f"  - {col}: min={stats['min']:.4f}, max={stats['max']:.4f}, "
            f"mean={stats['mean']:.4f}, median={stats['median']:.4f}, std={stats['std']:.4f}"
        )

    print("\n--- Ringkasan Kategorikal ---")
    if not report.categorical_summary:
        print("  (Tidak ada kolom kategorikal)")
    for col, stats in report.categorical_summary.items():
        print(f"  - {col}: unique={stats['n_unique']}, dist={stats['distribution']}")

    print("\n--- Deteksi Outlier (IQR 1.5x) ---")
    if not report.outliers_iqr:
        print("  (Tidak ada outlier IQR)")
    for col, info in report.outliers_iqr.items():
        print(
            f"  - {col}: count={info['count']}, bounds=[{info['lower_bound']}, {info['upper_bound']}], "
            f"values={info['values']}"
        )

    print("\n--- Pemeriksaan Plausibility ---")
    if not report.plausibility_flags:
        print("  Semua kolom numerik dalam rentang wajar.")
    for flag in report.plausibility_flags:
        print(f"  [!] {flag}")

    print("\n--- Identifier & Potensi Data Leakage ---")
    for note in report.identifier_leakage_notes:
        print(f"  - {note}")

    print("\n--- Kelengkapan Variabel Terdokumentasi ---")
    print(f"  Missing documented : {report.missing_documented_columns}")
    print(f"  Extra columns      : {report.extra_columns}")

    print("\n--- Peringatan ---")
    for w in report.warnings:
        print(f"  [WARN] {w}")

    out_dir = ROOT_DIR / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "dataset_audit_report.json"
    out_file.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    print(f"\nLaporan disimpan ke: {out_file}")


if __name__ == "__main__":
    main()
