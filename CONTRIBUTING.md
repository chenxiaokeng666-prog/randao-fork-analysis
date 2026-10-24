# Contributing

Contributions are welcome: new attack variants, parameter sweeps, baselines, plots, fixes to the post, or checks against other implementations. Look for issues labelled `good first issue`.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
pytest                       # pins the paper's published numbers
ruff check . && ruff format --check .
python scripts/make_figures.py   # regenerates post/figures/ (a few minutes)
```

To preview the post, install [Quarto](https://quarto.org) and run `quarto preview`.

## Rules for models and numbers

- **Every number needs a check.** A new model or variant comes with a test that pins it to a published value, or to an independent method (for example, a Monte Carlo run within 3 standard errors of the exact value).
- **Never loosen a tolerance to make a test pass.** If something does not reproduce, write it down in the README's "Fidelity" section.
- Cite the paper, section and equation in the docstring.
- Keep the package small: numpy and matplotlib only, and laptop-fast.
- Seed every random number generator.

## Adding a variant

1. Put the model in `src/randaosim/` with a docstring that states its assumptions.
2. Add tests in `tests/`.
3. If it changes a figure, add or update a function in `plots.py` and run `scripts/make_figures.py`.
4. Add a section to `notebooks/reproduce.ipynb` if it reproduces something from a paper.

## Pull requests

Keep them focused, use conventional commit messages (`feat:`, `fix:`, `docs:`, `test:`), and fill in the checklist in the PR template.
