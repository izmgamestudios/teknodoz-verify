import ipaddress

import pytest

from verify import url_guard
from verify.url_guard import UrlRejected, check_url


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("TEKNODOZ_ALLOW_ANY_HOST", raising=False)
    monkeypatch.delenv("TEKNODOZ_EXTRA_ALLOWED_HOSTS", raising=False)


def _fake_resolve(ips):
    def _resolve(host, port):
        return [ipaddress.ip_address(ip) for ip in ips]

    return _resolve


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://youtu.be/dQw4w9WgXcQ",
        "https://www.tiktok.com/@user/video/123",
        "https://vimeo.com/12345",
        "http://x.com/user/status/1",
    ],
)
def test_accepts_supported_platforms(monkeypatch, url):
    monkeypatch.setattr(url_guard, "_resolve", _fake_resolve(["142.250.1.1"]))
    assert check_url(url).url == url


@pytest.mark.parametrize(
    "url",
    [
        "",
        "   ",
        "ftp://youtube.com/video",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "https://user:pass@youtube.com/watch?v=1",
        "https://youtube.com:8080/watch?v=1",
        "http://127.0.0.1/video.mp4",
        "http://[::1]/video.mp4",
        "http://169.254.169.254/latest/meta-data",
        "http://localhost/video.mp4",
        "https://evil.example.com/video.mp4",
        "https://youtube.com.evil.com/watch",
        "https://notyoutube.com/watch",
        "https://youtube.com/watch?v=1 2",
        "https://youtube.com/" + "a" * 3000,
    ],
)
def test_rejects_unsafe_or_unsupported(monkeypatch, url):
    monkeypatch.setattr(url_guard, "_resolve", _fake_resolve(["142.250.1.1"]))
    with pytest.raises(UrlRejected):
        check_url(url)


@pytest.mark.parametrize("ip", ["10.0.0.5", "192.168.1.1", "127.0.0.1", "169.254.169.254", "::ffff:10.0.0.1", "fd00::1"])
def test_rejects_allowed_host_resolving_to_private_ip(monkeypatch, ip):
    monkeypatch.setattr(url_guard, "_resolve", _fake_resolve([ip]))
    with pytest.raises(UrlRejected):
        check_url("https://www.youtube.com/watch?v=1")


def test_rejects_when_any_resolved_ip_is_private(monkeypatch):
    monkeypatch.setattr(url_guard, "_resolve", _fake_resolve(["142.250.1.1", "10.0.0.1"]))
    with pytest.raises(UrlRejected):
        check_url("https://www.youtube.com/watch?v=1")


def test_allow_any_host_flag(monkeypatch):
    monkeypatch.setenv("TEKNODOZ_ALLOW_ANY_HOST", "1")
    monkeypatch.setattr(url_guard, "_resolve", _fake_resolve(["93.184.216.34"]))
    assert check_url("https://cdn.example.com/clip.mp4").host == "cdn.example.com"


def test_extra_allowed_hosts(monkeypatch):
    monkeypatch.setenv("TEKNODOZ_EXTRA_ALLOWED_HOSTS", "media.teknodoz.com")
    monkeypatch.setattr(url_guard, "_resolve", _fake_resolve(["93.184.216.34"]))
    assert check_url("https://media.teknodoz.com/a.mp4").host == "media.teknodoz.com"
