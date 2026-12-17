import jax

jax.config.update("jax_enable_x64", True)  # all statistical tests run in float64
# (src/, benchmarks/ and tests/ are put on sys.path by [tool.pytest.ini_options] in
# pyproject.toml)


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "slow: long-running case (deselect with -m 'not slow')"
    )
