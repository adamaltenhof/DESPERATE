"""Shared fixtures: headless matplotlib, the repo's example data, and small TopSpin parameter files."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pytest  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
EXAMPLES = REPO / "Experimental Datasets"
SIMULATIONS = REPO / "simulations"


def example(*parts):
    """Path to example data in the repository; skips the test when it is not there (e.g. from the sdist)."""
    path = EXAMPLES.joinpath(*parts)
    if not path.exists():
        pytest.skip(f"example data not present: {path.relative_to(REPO)}")
    return path


def simulation(name):
    path = SIMULATIONS / name
    if not path.exists():
        pytest.skip(f"simulation not present: simulations/{name}")
    return path


def write_acqus(folder, sw, d=None, l=None, p=None, decim=None, in0=None):
    """Write a minimal TopSpin acqus with the parameters DESPERATE reads."""
    lines = ["##TITLE= test", f"##$SW_h= {sw}"]
    if decim is not None:
        lines.append(f"##$DECIM= {decim}")
    if d is not None:
        lines += ["##$D= (0..63)", " ".join(str(x) for x in d)]
    if l is not None:
        lines += ["##$L= (0..31)", " ".join(str(x) for x in l)]
    if p is not None:
        lines += ["##$P= (0..63)", " ".join(str(x) for x in p)]
    if in0 is not None:
        lines += ["##$IN= (0..63)", f"{in0} 0 0"]
    lines.append("##END=")
    (Path(folder) / "acqus").write_text("\n".join(lines) + "\n")
