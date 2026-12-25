import pytest

from lambda_src.model import train_model


@pytest.fixture(scope="session")
def trained_model():
    return train_model()
