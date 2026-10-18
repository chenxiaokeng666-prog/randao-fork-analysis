"""randaosim: a small simulator for RANDAO manipulation and Bitcoin selfish mining.

Modules:
- ``model``: the i.i.d. slot model of one epoch (tail length and slot counts).
- ``selfish_mixing``: the optimal selfish-mixing strategy of Alpturer & Weinberg (AFT'24).
- ``montecarlo``: Monte Carlo simulation of a selfish-mixing policy.
- ``bitcoin``: Eyal & Sirer selfish mining (closed form and Monte Carlo).
"""

from . import bitcoin, model, montecarlo, selfish_mixing

__all__ = ["bitcoin", "model", "montecarlo", "selfish_mixing"]
__version__ = "0.1.0.dev0"
