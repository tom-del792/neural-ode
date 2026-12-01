"""mlcore: generic machine learning building blocks in JAX.

Networks (`mlp`), scaling of inputs and outputs (`scaling`), losses (`loss`),
the optimization (`fit`) and saved weights (`checkpoint`). Nothing here knows
a mechanistic model or a substance: the modules train the arrays of any
equinox pytree on a loss, so hybrid models and other projects share them.
"""

import jax

# double precision, as the simulations of sbml2jax need it
jax.config.update("jax_enable_x64", True)

__version__ = "0.1.0"
