"""randaosim: a small simulator for RANDAO manipulation and Bitcoin selfish mining.

Modules:
- ``model``: the i.i.d. slot model of one epoch (tail length and slot counts).
- ``selfish_mixing``: the optimal selfish-mixing strategy of Alpturer & Weinberg (AFT'24).
- ``montecarlo``: Monte Carlo simulation of the selfish-mixing and forking policies.
- ``attack_strings`` / ``forking``: the EAS(2, 1) selfish mixing + forking model of Nagy et al. (2025).
- ``bitcoin``: Eyal & Sirer selfish mining (closed form and Monte Carlo).
"""

from . import attack_strings, bitcoin, forking, model, montecarlo, selfish_mixing

__all__ = ["attack_strings", "bitcoin", "forking", "model", "montecarlo", "selfish_mixing"]
__version__ = "0.1.0.dev0"
