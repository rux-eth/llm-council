"""Suite-wide network guard: any real socket connection, name lookup or UDP send raises.

Installed when this module is first imported. `tests/fake_openrouter.py`
imports it, and so does every test module that talks to the client, so the
guard is in place before any test runs: `unittest discover` imports every
test module before it runs the first test, and the patch is process-wide.

The guard raises `NetworkBlocked`, a subclass of `AssertionError`. It is
deliberately not an `OSError`, so the client cannot mistake a blocked
connection for an ordinary network failure and turn it into a result.

Standard library only. Runs on Python 3.9 and later.
"""

import socket
import threading


class NetworkBlocked(AssertionError):
    """Raised when code under test tries to reach the network."""


# Every blocked attempt, as (what, detail). Tests may assert this stays empty.
attempts = []

_lock = threading.Lock()


def _make_guard(what):
    def guard(*args, **kwargs):
        detail = repr(args[1:] if what.startswith("socket.socket") else args)
        with _lock:
            attempts.append((what, detail))
        raise NetworkBlocked(
            "Tests must not open a network connection (%s was called)." % what
        )

    guard.netguard = True
    return guard


def install():
    """Patch the socket module so that connecting or resolving raises."""
    if is_installed():
        return
    socket.socket.connect = _make_guard("socket.socket.connect")
    socket.socket.connect_ex = _make_guard("socket.socket.connect_ex")
    socket.create_connection = _make_guard("socket.create_connection")
    socket.getaddrinfo = _make_guard("socket.getaddrinfo")
    socket.gethostbyname = _make_guard("socket.gethostbyname")
    socket.gethostbyname_ex = _make_guard("socket.gethostbyname_ex")
    socket.gethostbyaddr = _make_guard("socket.gethostbyaddr")
    socket.getnameinfo = _make_guard("socket.getnameinfo")
    socket.socket.sendto = _make_guard("socket.socket.sendto")


def is_installed():
    return all(
        getattr(target, "netguard", False)
        for target in (
            socket.socket.connect,
            socket.socket.connect_ex,
            socket.create_connection,
            socket.getaddrinfo,
            socket.gethostbyname,
            socket.gethostbyname_ex,
            socket.gethostbyaddr,
            socket.getnameinfo,
            socket.socket.sendto,
        )
    )


install()
