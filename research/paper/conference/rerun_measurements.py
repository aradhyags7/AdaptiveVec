"""Rerun precision and the corrected calibration experiment in isolation."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
import statistics
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, required=True, help="AdaptiveVec checkout with local SIFT data")
parser.add_argument("--out", type=Path, required=True, help="New directory for rerun artifacts")
parser.add_argument("--compiler", default="C:/msys64/ucrt64/bin/g++.exe")
args = parser.parse_args()
ROOT = args.repo.resolve()
OUT = args.out.resolve()
OUT.mkdir(parents=True, exist_ok=False)
environment = dict(os.environ, OMP_NUM_THREADS="4", OMP_THREAD_LIMIT="4", OMP_DYNAMIC="FALSE")
compiler = args.compiler
commands = []

def run(args, label):
    args = list(map(str, args))
    print(label, flush=True)
    result = subprocess.run(args, cwd=ROOT, env=environment, capture_output=True, text=True, errors="replace")
    recorded = [arg.replace(str(OUT), "{run_output}") for arg in args]
    commands.append({"args": recorded, "exit_code": result.returncode})
    (OUT / f"{label}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        print(result.stdout, result.stderr, flush=True)
        result.check_returncode()
    return result.stdout

started = datetime.now(timezone.utc).isoformat()
flags = ["-std=c++17", "-O3", "-mavx2", "-mfma", "-fopenmp"]
precision_exe = OUT / "precision.exe"
calibration_exe = OUT / "calibration.exe"
run([compiler, "--version"], "compiler")
run([compiler, *flags, "cpp/benchmark_fresh_precision.cpp", "-o", precision_exe, "-lpsapi"], "build_precision")
runner = ROOT / "cpp/phase6_4_runner.cpp"
source = runner.read_text(encoding="utf-8")
prefix = source.split("int main() {", 1)[0]
calibration = source.split("        size_t calib_n = 10000;", 1)[1].split("        // 6 Deterministic State Tests:", 1)[0]
main = r'''
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    std::vector<float> sift_data, sift_queries;
    size_t sift_n=0, sift_dim=0, sift_qn=0, sift_qdim=0;
    load_fvecs("data/sift_subset_100k.fvecs", sift_data, sift_n, sift_dim, 10000);
    load_fvecs("data/sift_query.fvecs", sift_queries, sift_qn, sift_qdim, 700);
    if (sift_n != 10000 || sift_qn != 700 || sift_dim != sift_qdim) return 3;
    size_t calib_n = 10000;
''' + calibration + r'''
    std::ofstream out(argv[1]);
    if (!out) return 4;
    out << std::fixed << std::setprecision(6)
        << "{\n\"vectors\": " << calib_n << ",\n\"dims\": " << sift_dim
        << ",\n\"selection_range\": [0, 200],\n\"evaluation_range\": [200, 700]"
        << ",\n\"status\": \"" << to_string(rep.status)
        << "\",\n\"has_candidate\": " << (deployed_idx ? "true" : "false")
        << ",\n\"m\": " << rep.selected_config.m
        << ",\n\"ef_construction\": " << rep.selected_config.ef_construction
        << ",\n\"ef_search\": " << rep.selected_config.ef_search
        << ",\n\"precision\": \"" << rep.selected_config.precision
        << "\",\n\"adaptive_search\": " << (rep.selected_config.enable_ada_ef ? "true" : "false")
        << ",\n\"selected_mean\": " << rep.selected_config.recall_mean
        << ",\n\"selected_low\": " << rep.selected_config.recall_ci_lower
        << ",\n\"selected_high\": " << rep.selected_config.recall_ci_upper
        << ",\n\"evaluation_mean\": " << deploy_res.recall_at_10
        << ",\n\"evaluation_low\": " << deploy_res.ci_lower
        << ",\n\"evaluation_high\": " << deploy_res.ci_upper
        << ",\n\"owned_mib\": " << deploy_owned_mb
        << ",\n\"p99_ms\": " << deploy_res.p99_ms
        << ",\n\"qps\": " << deploy_res.qps << "\n}\n";
    return out ? 0 : 5;
}
'''
harness = OUT / "calibration_holdout.cpp"
harness.write_text(prefix + main, encoding="utf-8")
run([compiler, *flags, "-Icpp", "-Ithird_party/hnswlib", harness, "-o", calibration_exe, "-lpsapi"], "build_calibration")
run([calibration_exe, OUT / "calibration.json"], "calibration")
for r, modes in enumerate([("fp32", "sq8", "sq4"), ("sq8", "sq4", "fp32"), ("sq4", "fp32", "sq8")], 1):
    for mode in modes:
        label = f"{mode}_{r}"
        run([precision_exe, "--precision", mode, "--output", OUT / f"{label}.json"], label)
summary = {}
for mode in ("fp32", "sq8", "sq4"):
    runs = [json.loads((OUT / f"{mode}_{i}.json").read_text()) for i in range(1, 4)]
    summary[mode] = {
        key: {"mean": statistics.mean(row[key] for row in runs),
              "sd": statistics.stdev(row[key] for row in runs),
              "min": min(row[key] for row in runs), "max": max(row[key] for row in runs)}
        for key in ("recall_at_10", "qps", "build_time_sec", "logical_compressed_mb",
                    "resident_fp32_bytes", "total_index_owned_mb",
                    "process_working_set_mb", "peak_working_set_mb")
    }
(OUT / "precision_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
paths = ["data/sift_subset_100k.fvecs", "data/sift_query.fvecs",
         "cpp/phase6_4_runner.cpp", "cpp/benchmark_fresh_precision.cpp",
         "cpp/adaptive_hnsw.hpp", "cpp/auto_calibrator.hpp"]
metadata = {"started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
            "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "threads": 4, "commands": commands,
            "inputs_sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}}
(OUT / "run_manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
