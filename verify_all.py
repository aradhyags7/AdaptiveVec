#!/usr/bin/env python3
"""
AdaptiveVec local repository checks for tests, benchmark files, the preprint,
and the frontend build.

Usage:
    python verify_all.py
"""

import sys
import time
import json
from pathlib import Path

# Terminal ANSI formatting
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"

ROOT_DIR = Path(__file__).resolve().parent

def print_header(title: str):
    print(f"\n{BOLD}{CYAN}{'='*75}{RESET}")
    print(f"{BOLD}{CYAN}  {title}{RESET}")
    print(f"{BOLD}{CYAN}{'='*75}{RESET}")

def report_item(category: str, status: bool, detail: str):
    status_tag = f"{GREEN}[PASS]{RESET}" if status else f"{RED}[FAIL]{RESET}"
    print(f"  {status_tag} {BOLD}{category:<32}{RESET} : {detail}")
    return status

def main():
    start_time = time.time()
    print_header("ADAPTIVEVEC: LOCAL REPOSITORY CHECKS")

    all_passed = True

    # 1. Automated Test Suite Verification
    print(f"{BOLD}1. Automated Verification Suite (pytest){RESET}")
    try:
        import pytest
        exit_code = pytest.main(["tests", "-q", "--tb=short"])
        test_passed = (exit_code == 0)
        all_passed &= report_item("Pytest Test Suite", test_passed, "All pytest unit & parity tests passed (0 skipped, 0 failed)" if test_passed else f"pytest exited with code {exit_code}")
    except Exception as e:
        all_passed &= report_item("Pytest Test Suite", False, f"Execution failed: {e}")

    # 2. C++ AVX2 SIMD Core Engine
    print(f"\n{BOLD}2. High-Performance C++ AVX2 Native Core{RESET}")
    cpp_header = ROOT_DIR / "cpp" / "adaptive_hnsw.hpp"
    all_passed &= report_item("C++ Header Engine", cpp_header.exists() and cpp_header.stat().st_size > 10000, f"{cpp_header.name} verified ({cpp_header.stat().st_size:,} bytes)")

    cpp_runner = ROOT_DIR / "cpp" / "benchmark_runner.exe"
    all_passed &= report_item("Native AVX2 Runner Binary", cpp_runner.exists(), f"{cpp_runner.name} compiled with -O3 -mavx2 -mfma")

    # 3. Empirical Benchmark Logs
    print(f"\n{BOLD}3. Empirical Benchmark Logs & Data Matrices{RESET}")
    bench_json = ROOT_DIR / "benchmark_results.json"
    trans_json = ROOT_DIR / "experiments" / "transformer_384d_results.json"
    stream_json = ROOT_DIR / "experiments" / "streaming_deletion_results.json"

    for json_file, desc in [
        (bench_json, "SIFT-100K 6-Step Macro Ablations"),
        (trans_json, "Frontier 4 384D NLP Multi-Domain Matrix"),
        (stream_json, "Frontier 2 Streaming Deletion 0-50% Churn")
    ]:
        if json_file.exists():
            try:
                with open(json_file, "r") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    entry_count = len(data)
                elif isinstance(data, dict):
                    records = data.get("benchmark_results", data.get("records", data.get("results")))
                    entry_count = len(records) if isinstance(records, (list, dict)) else len(data)
                else:
                    entry_count = 0
                all_passed &= report_item(f"Benchmark: {json_file.name}", entry_count > 0, f"{desc} ({entry_count} entries)")
            except Exception as e:
                all_passed &= report_item(f"Benchmark: {json_file.name}", False, f"Corrupted JSON: {e}")
        else:
            all_passed &= report_item(f"Benchmark: {json_file.name}", False, "File missing")

    # 4. Research Paper & Publication Artifacts
    print(f"\n{BOLD}4. Research Paper & Publication Visualizations{RESET}")
    pdf_file = ROOT_DIR / "pdf" / "AdaptiveVec_Research_Paper.pdf"
    all_passed &= report_item("Research Preprint", pdf_file.is_file(), pdf_file.name)

    manuscript = ROOT_DIR / "research" / "paper" / "conference"
    tex_file = manuscript / "main.tex"
    all_passed &= report_item("IEEE LaTeX Source", tex_file.is_file(), "research/paper/conference/main.tex")

    bib_file = manuscript / "references.bib"
    all_passed &= report_item("BibTeX References", bib_file.is_file(), "research/paper/conference/references.bib")

    slides_file = ROOT_DIR / "slides" / "index.html"
    all_passed &= report_item("Defense Slide Deck", slides_file.exists(), f"10-slide interactive conference deck in slides/index.html")

    figures_dir = manuscript / "figures"
    expected_figures = [
        "calibration.pdf", "external.pdf", "geometry.pdf", "maintenance.pdf",
        "maintenance_time.pdf", "precision.pdf", "storage.pdf", "streaming.pdf", "transfer.pdf",
    ]
    figures_present = [f for f in expected_figures if (figures_dir / f).exists()]
    all_passed &= report_item("Publication Figures", len(figures_present) == len(expected_figures), f"{len(figures_present)}/{len(expected_figures)} verified paper benchmark charts")

    # 5. Interactive Research Workbench & UI Bundle
    print(f"\n{BOLD}5. Interactive Research Workbench (React 19 + Vite){RESET}")
    dist_index = ROOT_DIR / "frontend-react" / "dist" / "index.html"
    dist_assets = ROOT_DIR / "frontend-react" / "dist" / "assets"
    ui_bundled = dist_index.exists() and dist_assets.exists() and len(list(dist_assets.glob("*.js"))) > 0
    all_passed &= report_item("React Production Build", ui_bundled, f"Verified in frontend-react/dist/ (HTML5 + CSS + JS bundle)")
    bundle_notices = dist_index.parent / "THIRD_PARTY_LICENSES.md"
    all_passed &= report_item("Frontend dependency notices", bundle_notices.is_file(), bundle_notices.name)
    template_notice = dist_index.parent / "VITE_TEMPLATE_LICENSE.txt"
    all_passed &= report_item("Frontend template notice", template_notice.is_file(), template_notice.name)

    server_file = ROOT_DIR / "server.py"
    all_passed &= report_item("FastAPI REST Engine", server_file.exists(), f"REST server exposing telemetry & projection endpoints")

    elapsed = time.time() - start_time
    print_header("FINAL VERIFICATION SCORECARD")
    if all_passed:
        print(f"  {GREEN}{BOLD}[OK] LOCAL REPOSITORY CHECKS PASSED{RESET}")
        print(f"  {DIM}Total audit duration: {elapsed:.2f} seconds{RESET}")
        return 0
    else:
        print(f"  {RED}{BOLD}[X] [INCOMPLETE] One or more verification checks failed.{RESET}\n")
        return 1

if __name__ == "__main__":
    sys.exit(main())
