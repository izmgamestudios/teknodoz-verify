"""URL validation for the public "verify by link" flow.

A public form that makes the server fetch arbitrary URLs is a classic SSRF
vector (OWASP A10). This module rejects anything that is not an http(s) URL
pointing at a public host, and by default only allows well-known video
platforms. Set TEKNODOZ_ALLOW_ANY_HOST=1 to accept any public host (for
example direct .mp4 links) at the cost of a wider attack surface.
"""

from __future__ import annotations

import ipaddress
import os
import socket
from dataclasses import dataclass
from urllib.parse import urlsplit

MAX_URL_LENGTH = 2048

DEFAULT_ALLOWED_HOSTS: frozenset[str] = frozenset(
    {
        "youtube.com",
        "youtu.be",
        "tiktok.com",
        "instagram.com",
        "x.com",
        "twitter.com",
        "vimeo.com",
        "dailymotion.com",
        "reddit.com",
        "v.redd.it",
        "facebook.com",
        "fb.watch",
        "streamable.com",
    }
)


class UrlRejected(ValueError):
    """Raised when a URL must not be fetched. The message is safe to show users."""


@dataclass(frozen=True)
class CheckedUrl:
    url: str
    host: str


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def allowed_hosts() -> frozenset[str]:
    extra = os.getenv("TEKNODOZ_EXTRA_ALLOWED_HOSTS", "")
    extra_hosts = {h.strip().lower() for h in extra.split(",") if h.strip()}
    return DEFAULT_ALLOWED_HOSTS | extra_hosts


def _host_matches(host: str, allowed: frozenset[str]) -> bool:
    return any(host == a or host.endswith("." + a) for a in allowed)


def _is_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast


def _resolve(host: str, port: int) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    try:
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise UrlRejected("Alan adı çözümlenemedi (domain could not be resolved).") from exc
    return [ipaddress.ip_address(info[4][0].split("%", 1)[0]) for info in infos]


def check_url(raw: str, *, resolve: bool = True) -> CheckedUrl:
    """Validate a user-supplied URL. Raises UrlRejected with a user-facing reason."""
    url = (raw or "").strip()
    if not url:
        raise UrlRejected("Bir video linki girin (please paste a video URL).")
    if len(url) > MAX_URL_LENGTH:
        raise UrlRejected("Link çok uzun (URL too long).")
    if any(ch.isspace() for ch in url) or any(ord(ch) < 32 for ch in url):
        raise UrlRejected("Link geçersiz karakter içeriyor (invalid characters).")

    parts = urlsplit(url)
    if parts.scheme.lower() not in {"http", "https"}:
        raise UrlRejected("Sadece http/https linkleri desteklenir.")
    if parts.username or parts.password:
        raise UrlRejected("Kullanıcı bilgisi içeren linkler kabul edilmez.")

    host = (parts.hostname or "").rstrip(".").lower()
    if not host:
        raise UrlRejected("Linkte alan adı yok (missing host).")

    try:
        port = parts.port or (443 if parts.scheme.lower() == "https" else 80)
    except ValueError as exc:
        raise UrlRejected("Geçersiz port.") from exc
    if port not in {80, 443}:
        raise UrlRejected("Sadece standart portlar (80/443) desteklenir.")

    try:
        literal_ip = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        literal_ip = None
    if literal_ip is not None:
        raise UrlRejected("IP adresli linkler kabul edilmez; alan adı kullanın.")
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        raise UrlRejected("Yerel ağ adresleri kabul edilmez.")

    if not _env_flag("TEKNODOZ_ALLOW_ANY_HOST") and not _host_matches(host, allowed_hosts()):
        raise UrlRejected(
            "Bu site henüz desteklenmiyor. Desteklenenler: YouTube, TikTok, Instagram, X, "
            "Vimeo, Dailymotion, Reddit, Facebook, Streamable."
        )

    if resolve:
        addresses = _resolve(host, port)
        if not addresses or not all(_is_public_ip(ip) for ip in addresses):
            raise UrlRejected("Bu link özel/iç ağ adresine çıkıyor; kabul edilmez.")

    return CheckedUrl(url=url, host=host)
