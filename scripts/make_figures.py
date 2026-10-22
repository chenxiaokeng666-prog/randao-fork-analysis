"""Regenerate every figure in post/figures/ (deterministic; a few minutes on a laptop)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.rcParams["svg.hashsalt"] = "randaosim"  # stable SVG ids
matplotlib.rcParams["svg.fonttype"] = "none"

from randaosim import plots  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "post" / "figures"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = {
        "effective_share": plots.effective_share,
        "gain_over_honest": plots.gain_over_honest,
        "utilities": plots.utilities,
        "convergence": plots.convergence,
        "action_mix": lambda: plots.action_mix()[0],
        "proposer_boost": plots.proposer_boost,
        "epoch_length": plots.epoch_length,
        "bitcoin_gamma": plots.bitcoin_gamma,
    }
    only = set(sys.argv[1:])
    for name, fn in jobs.items():
        if only and name not in only:
            continue
        t = time.time()
        fig = fn()
        fig.savefig(OUT / f"{name}.svg", metadata={"Date": None})
        print(f"{name:18s} {time.time() - t:5.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
