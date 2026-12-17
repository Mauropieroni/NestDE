import jax

jax.config.update("jax_enable_x64", True)  # exact-value checks run in float64
