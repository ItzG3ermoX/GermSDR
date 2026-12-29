import pytest

from backend import auth


@pytest.fixture(autouse=True)
def test_client_counts_as_local(monkeypatch):
    """Starlette's TestClient introduces itself as testclient -> testserver."""
    monkeypatch.setattr(auth, "LOCAL_PEERS", auth.LOCAL_PEERS | {"testclient"})
    monkeypatch.setattr(auth, "LOCAL_HOSTS", auth.LOCAL_HOSTS | {"testserver"})
