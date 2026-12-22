import pytest


@pytest.fixture(scope="session")
def results():
    from tailrisk import cli
    return cli.load_results()


@pytest.fixture(scope="session")
def ev(results):
    return results[0]


@pytest.fixture(scope="session")
def rob(results):
    return results[1]
