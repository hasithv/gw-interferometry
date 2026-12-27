"""Run both offline studies. Results go to replay/, leaving the publication snapshots intact."""

import argparse, os, subprocess, sys
from pathlib import Path

root = Path(__file__).resolve().parent
beams = "C5 Gauss cone17 H7 Tao O4_c O12_c"


def run(cmd):
    print("\nRunning", cmd, flush=True)
    subprocess.run([sys.executable, "-B", *cmd.split()], cwd=root, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kat",
        action="store_true",
        help="use installed FINESSE 2 for free spectra and sol00 transfer",
    )
    parser.add_argument(
        "--study", choices=["both", "beams", "broadband"], default="both"
    )
    parser.add_argument(
        "--rebuild-fields",
        action="store_true",
        help="overwrite saved optical responses using previously prepared mirror maps",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Do not disable assertions")
    for k in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[k] = "1"
    if args.study != "beams":
        extra = " --kat" if args.kat else ""
        run("broadband/run.py --full --stability" + extra)
        run("broadband/transfer.py" + extra)
        run("publish_results.py broadband")
    if args.study != "broadband":
        if args.rebuild_fields:
            run("beams/metrology/prepare.py")
            run("beams/layout.py med " + beams)
            run("beams/extract.py med 130s " + beams)
            run("beams/threshold.py " + beams)
        run("beams/score.py " + beams)
        run("beams/evaluate.py")
        run("beams/results.py")
        run("publish_results.py beams")
    print("Checks passed. See replay/.")
