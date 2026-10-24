# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- `randaosim` package:
  - `selfish_mixing`: optimal selfish mixing (Alpturer & Weinberg), reproducing Table 2 of Nagy et al. (2025) to four decimals.
  - `forking` and `attack_strings`: the EAS(2,1) selfish mixing + forking model and Theorem 1, with a tail cap `m` for convergence studies.
  - `bitcoin`: Eyal & Sirer selfish mining (closed form and Monte Carlo).
  - `montecarlo`: simulations of the selfish-mixing and forking policies.
  - `plots`: figures for the post.
- Tests pinning the paper's published numbers.
- `notebooks/reproduce.ipynb` and `scripts/make_figures.py`.
- The revised post as a Quarto site (`post/index.qmd`).
