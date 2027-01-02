import pytest

from skydiscover.optimize.extras.monitor.server import _same_origin


@pytest.mark.parametrize(
    "origin,allowed",
    [
        (None, True),  # not a browser
        ("http://127.0.0.1:8765", True),  # the dashboard this server serves
        ("http://evil.example", False),
        ("null", False),
    ],
)
def test_only_the_served_dashboard_opens_the_socket(origin, allowed):
    headers = {"host": "127.0.0.1:8765"}
    if origin:
        headers["origin"] = origin
    assert _same_origin(headers) is allowed
