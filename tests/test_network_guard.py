import socket

import pytest


def test_external_connections_are_blocked() -> None:
    with socket.socket() as sock, pytest.raises(RuntimeError, match="network access blocked"):
        sock.connect(("192.0.2.1", 80))
