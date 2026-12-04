"""Write a Strata expert profile (the order experts fill the VRAM cache) for a model with any layer count.

Strata's terminal/tools/make_profile.py has its layer count fixed at 48. Qwen4-35B-A3B routes in 40 layers, so this
imports it, sets the layer count, and writes the default (no-calibration) ranking.

usage: python strata_expert_profile.py --strata <strata source> --layers 40 --experts 256 --out <file>
"""
import argparse
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strata", required=True, help="Strata source tree")
    ap.add_argument("--layers", type=int, required=True, help="routing layers")
    ap.add_argument("--experts", type=int, required=True, help="experts per layer")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.strata) / "terminal" / "tools"))
    import make_profile as mp  # noqa: E402

    mp.N_LAYER = a.layers
    ranked, counts = mp.rank_profile([], {}, a.experts, no_base=True)
    mp.write_profile(a.out, ranked, a.experts)
    if mp.read_profile(a.out, a.experts) != ranked:
        raise SystemExit(f"{a.out}: read back differs")
    print(f"wrote {a.out}: {len(ranked)} layer/expert pairs")


if __name__ == "__main__":
    main()
