"""Run the remaining Milestone 1 pipeline in the right order (repository root).

    python src/run_milestone1.py                # VAL stage: caches, ALL, Tables 1.2/1.3 (VAL), 1.4 (VAL), 1.5, figures
    python src/run_milestone1.py --final-test   # TEST stage: run ONCE after the VAL results have been reviewed

VAL stage
  1. unit tests
  2. handcrafted cache TRAIN/VAL/TEST            (src/extract_handcrafted.py; skipped if it exists)
  3. Swin-Tiny TEST cache                         (src/extract_transformer.py; skipped if it exists)
  4. BoVW cache                                   (src/run_bovw.py; skipped if it exists)
  5. ALL = handcrafted + Swin-Tiny + BoVW         (src/build_all.py)
  6. Tables 1.2 / 1.3 on VAL, choices frozen      (src/run_knn_tables.py)
  7. Table 1.4 on VAL, K-NN setting of ALL from step 6 (src/run_mrmr.py)
  8. descriptor figures with the final settings   (src/make_m1_figures.py)
  9. Table 1.5 and accuracy-vs-cost figure        (src/run_cost_table.py)
TEST stage
  Tables 1.2 / 1.3 on TEST with the frozen choices, Table 1.4 on TEST, Table 1.5 again.

--force re-extracts caches that already exist. Every step prints the command it runs, so any step can
also be run by hand.
"""
import argparse
import json
import os
import subprocess
import sys

SRC = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def run(args, title):
    print(f"\n=== {title}\n$ {' '.join(['python'] + args)}", flush=True)
    subprocess.run([PY] + args, check=True)


def exists(*paths):
    return all(os.path.exists(p) for p in paths)


def all_setting(knn_dir="results/knn"):
    with open(os.path.join(knn_dir, "knn_decisions.json"), encoding="utf-8") as f:
        c = json.load(f)["chosen"]["ALL"]
    return str(c["k"]), c["metric"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--final-test", action="store_true", help="TEST stage (once, after VAL decisions are frozen)")
    p.add_argument("--force", action="store_true", help="re-extract caches that already exist")
    p.add_argument("--skip-tests", action="store_true")
    args = p.parse_args()
    s = lambda name: os.path.join(SRC, name)  # noqa: E731

    if args.final_test:
        k, metric = all_setting()
        run([s("run_knn_tables.py"), "--evaluate-test"], "Tables 1.2 / 1.3 on TEST (frozen choices)")
        run([s("run_mrmr.py"), "--knn-k", k, "--knn-metric", metric, "--evaluate-test"], "Table 1.4 on TEST")
        run([s("run_cost_table.py")], "Table 1.5")
        print("\nTEST stage done. Do not change any setting from now on; tag the commit m1-final after review.")
        return

    if not args.skip_tests:
        run(["-m", "pytest", "tests", "-q"], "unit tests")
    if args.force or not exists(*[f"features/handcrafted/handcrafted_{x}.npy" for x in ("train", "val", "test")]):
        run([s("extract_handcrafted.py")], "Method 1 cache (TRAIN/VAL/TEST)")
    if args.force or not exists("features/transformer/transformer_test.npy"):
        splits = ["train", "val", "test"] if (args.force or not exists(
            "features/transformer/transformer_train.npy", "features/transformer/transformer_val.npy")) else ["test"]
        run([s("extract_transformer.py"), "--splits", *splits], f"Method 2 cache ({'/'.join(splits).upper()})")
    if args.force or not exists(*[f"features/bovw/bovw_{x}.npy" for x in ("train", "val", "test")]):
        run([s("run_bovw.py")], "Method 3 cache (vocabulary chosen on VAL)")
    run([s("build_all.py")], "ALL + global feature dictionary")
    run([s("run_knn_tables.py")], "Tables 1.2 / 1.3 on VAL")
    k, metric = all_setting()
    run([s("run_mrmr.py"), "--knn-k", k, "--knn-metric", metric], f"Table 1.4 on VAL (K-NN of ALL: {metric}, K={k})")
    run([s("make_m1_figures.py")], "descriptor figures")
    run([s("run_cost_table.py")], "Table 1.5")
    print("\nVAL stage done. Review results/knn and results/mrmr, then run:  python src/run_milestone1.py --final-test")


if __name__ == "__main__":
    main()
