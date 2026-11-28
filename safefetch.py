"""Download a picture from an http(s) URL without letting the URL reach this computer or its network.

A picture URL comes from the model's tool call, so a prompt-injected call could point it at loopback, the LAN or a
cloud-metadata address. This module only fetches http/https, refuses any host that resolves to a non-public address
(loopback, private, link-local incl. 169.254.169.254, CGNAT, multicast, reserved, and the same ranges hidden inside
IPv6), and checks again at connect time on every hop: the socket is opened to the address that was checked (so a DNS
answer can't change between the check and the connection), with the original host kept for Host and TLS SNI.
Redirects are followed only to http/https and at most a few times, each one going through the same check. No proxy
is used, so DNS can't be handed to one. Standard library only, modelled on Hermes core's ``tools/url_safety.py``.
"""

from __future__ import annotations

import http.client
import ipaddress
import os
import socket
import urllib.error
import urllib.parse
import urllib.request
from typing import Optional, Union

IP = Union[ipaddress.IPv4Address, ipaddress.IPv6Address]

MAX_REDIRECTS = 5
MAX_BYTES = 64 * 1024 * 1024  # a reference picture, not a download manager

_BLOCKED_HOSTNAMES = frozenset({
    "localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback",
    "metadata.google.internal", "metadata.goog",
})
_BLOCKED_SUFFIXES = (".localhost", ".local", ".internal", ".home.arpa")
_CGNAT = ipaddress.ip_network("100.64.0.0/10")
_NAT64 = ipaddress.ip_network("64:ff9b::/96")


class UnsafeURL(ValueError):
    """The URL isn't http(s), or its host is (or resolves to) an address this plugin won't fetch from."""


def _embedded_v4(ip: IP) -> Optional[ipaddress.IPv4Address]:
    """An IPv4 address carried inside an IPv6 one (mapped, NAT64, 6to4, Teredo), which could hide a private target."""
    if ip.version != 6:
        return None
    if ip.ipv4_mapped:
        return ip.ipv4_mapped
    if ip in _NAT64:
        return ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    if ip.sixtofour:
        return ip.sixtofour
    if ip.teredo:
        return ip.teredo[1]
    return None


def ip_blocked(ip: IP) -> bool:
    """True for any address that isn't plainly public: loopback, private, link-local (incl. cloud metadata), CGNAT,
    multicast, unspecified, reserved, site-local, and those hidden inside IPv6."""
    inner = _embedded_v4(ip)
    if inner is not None and ip_blocked(inner):
        return True
    return (
        not ip.is_global
        or ip.is_loopback or ip.is_private or ip.is_link_local or ip.is_multicast
        or ip.is_unspecified or ip.is_reserved
        or (ip.version == 4 and ip in _CGNAT)
        or (ip.version == 6 and ip.is_site_local)
    )


def _host_blocked(host: str) -> bool:
    h = (host or "").strip().rstrip(".").lower()
    return not h or h in _BLOCKED_HOSTNAMES or h.endswith(_BLOCKED_SUFFIXES)


def check_url(url: str) -> urllib.parse.SplitResult:
    """The parsed URL when it may be fetched as far as can be told without DNS, else UnsafeURL."""
    try:
        parts = urllib.parse.urlsplit(url)
        host = parts.hostname or ""
        parts.port  # raises on a bad port
    except ValueError as e:
        raise UnsafeURL(f"not a usable URL ({e})") from None
    if parts.scheme.lower() not in ("http", "https"):
        raise UnsafeURL("only http and https picture URLs are fetched")
    if parts.username is not None or parts.password is not None:
        raise UnsafeURL("picture URLs with a user name or password aren't fetched")
    if _host_blocked(host):
        raise UnsafeURL(f"{host or 'that host'} is a local name")
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None and ip_blocked(literal):
        raise UnsafeURL(f"{host} is a private or local address")
    return parts


def vetted_address(host: str, port: int) -> str:
    """Resolve ``host`` and return one address to connect to. Refuses the host when any answer is non-public, so a
    name with one public and one private answer can't be used to reach the private one."""
    if _host_blocked(host):
        raise UnsafeURL(f"{host} is a local name")
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as e:
        raise UnsafeURL(f"can't find {host} ({e})") from None
    addrs: list[str] = []
    for family, _t, _p, _c, sockaddr in infos:
        if family not in (socket.AF_INET, socket.AF_INET6):
            continue
        a = str(sockaddr[0]).split("%", 1)[0]
        if ip_blocked(ipaddress.ip_address(a)):
            raise UnsafeURL(f"{host} points to a private or local address ({a})")
        addrs.append(a)
    if not addrs:
        raise UnsafeURL(f"can't find {host}")
    return addrs[0]


class _GuardedHTTPConnection(http.client.HTTPConnection):
    def connect(self) -> None:
        addr = vetted_address(self.host, self.port)
        self.sock = socket.create_connection((addr, self.port), self.timeout, self.source_address)


class _GuardedHTTPSConnection(http.client.HTTPSConnection):
    def connect(self) -> None:
        addr = vetted_address(self.host, self.port)
        sock = socket.create_connection((addr, self.port), self.timeout, self.source_address)
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)  # certificate checked for the name


class _HTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req: urllib.request.Request):  # type: ignore[override]
        return self.do_open(_GuardedHTTPConnection, req)


class _HTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req: urllib.request.Request):  # type: ignore[override]
        return self.do_open(_GuardedHTTPSConnection, req, context=self._context)


class _RedirectHandler(urllib.request.HTTPRedirectHandler):
    max_redirections = MAX_REDIRECTS

    def http_error_302(self, req, fp, code, msg, headers):  # type: ignore[override]
        # Check the next hop before urllib does anything with it: http(s) only, no local names or addresses. The
        # connection checks the DNS answer again.
        loc = headers.get("location") or headers.get("uri")
        if loc:
            check_url(urllib.parse.urljoin(req.full_url, loc))
        return super().http_error_302(req, fp, code, msg, headers)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def _opener() -> urllib.request.OpenerDirector:
    # Built from scratch, not build_opener(): that one adds ProxyHandler, FileHandler, FTPHandler and DataHandler.
    o = urllib.request.OpenerDirector()
    for h in (urllib.request.UnknownHandler(), urllib.request.HTTPDefaultErrorHandler(), urllib.request.HTTPErrorProcessor(),
              _HTTPHandler(), _HTTPSHandler(), _RedirectHandler()):
        o.add_handler(h)
    return o


def fetch(url: str, dest, *, timeout: float = 60.0, user_agent: str = "hermes-iv-studio", max_bytes: int = MAX_BYTES) -> None:
    """Save ``url`` to the file ``dest``. Raises UnsafeURL for a URL or address it won't fetch, and urllib's errors
    for an ordinary failure. A partly written file is removed."""
    check_url(url)
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    done = False
    try:
        with _opener().open(req, timeout=timeout) as r, open(dest, "wb") as f:
            got = 0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                got += len(chunk)
                if got > max_bytes:
                    raise UnsafeURL(f"the picture is over {max_bytes // (1024 * 1024)} MB")
                f.write(chunk)
        done = True
    except urllib.error.URLError as e:
        if isinstance(e.reason, UnsafeURL):  # raised inside connect(), wrapped by urllib
            raise e.reason from None
        raise
    finally:
        if not done:
            try:
                os.remove(dest)
            except OSError:
                pass
