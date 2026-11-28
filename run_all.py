"""
One-Command Pipeline Runner
===========================
Run everything: data loading, evaluation, expanded ablation, then dashboard.

Usage:
    python run_all.py                # evaluate + ablation + dashboard
    python run_all.py --mode evaluate
    python run_all.py --mode ablation
    python run_all.py --mode dashboard
    python run_all.py --mode tests
"""
import sys, os, subprocess, argparse, time
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

BANNER = """
╔══════════════════════════════════════════════════════════════════╗
║  Alzheimer's Early-Risk DSS — NIA PREPARE / MHAS Capstone       ║
║  Explainable · Calibrated · Fairness-Audited                    ║
╚══════════════════════════════════════════════════════════════════╝
"""

def run_step(label, fn_or_cmd):
    print(f"\n{'='*65}")
    print(f"  {label}")
    print(f"{'='*65}")
    t0 = time.perf_counter()
    if callable(fn_or_cmd):
        fn_or_cmd()
    else:
        result = subprocess.run(
            [sys.executable, "-X", "utf8"] + fn_or_cmd.split(),
            capture_output=False
        )
        if result.returncode != 0:
            print(f"[WARN] Step exited with code {result.returncode}")
    print(f"  Done in {time.perf_counter()-t0:.1f}s")


def main():
    print(BANNER)
    parser = argparse.ArgumentParser(
        description="One-command pipeline for the AD/ADRD Early-Risk Prediction System"
    )
    parser.add_argument(
        "--mode", default="all",
        choices=["all", "evaluate", "ablation", "ablation-expanded", "dashboard", "tests"],
        help="Which pipeline step(s) to run"
    )
    args = parser.parse_args()

    if args.mode in ("all", "evaluate"):
        run_step("STEP 1 — Full KPI evaluation + negative tests",
                 lambda: __import__("src.evaluation.evaluate_all",
                                    fromlist=["evaluate_complete_system"]).evaluate_complete_system())

    if args.mode in ("all", "ablation"):
        run_step("STEP 2 — Original 5-step modality ablation",
                 "src/evaluation/ablation_study.py")

    if args.mode in ("all", "ablation-expanded"):
        run_step("STEP 3 — Tier-1 expanded 10-step ablation",
                 "src/evaluation/ablation_expanded.py")

    if args.mode in ("all", "tests"):
        run_step("STEP 4 — pytest unit + integration tests",
                 lambda: subprocess.run(
                     [sys.executable, "-m", "pytest", "tests/", "-v", "--tb=short"],
                     capture_output=False
                 ))

    if args.mode in ("all", "dashboard"):
        print(f"\n{'='*65}")
        print("  STEP 5 — Launching 6-Tab Clinician Dashboard")
        print(f"{'='*65}")
        print("  Open: http://127.0.0.1:8050/")
        print("  Tabs: Calculator | Cohort | Calibration | Fairness | Neg.Tests | Ablation")
        print("  Press Ctrl+C to stop.\n")
        from src.dashboard.app import app, CFG
        app.run(host=CFG["dashboard"]["host"],
                port=CFG["dashboard"]["port"],
                debug=CFG["dashboard"]["debug"])


if __name__ == "__main__":
    main()
