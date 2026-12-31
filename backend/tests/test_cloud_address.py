"""The addresses a provider may have (``src.cloud.address``)."""

import pytest

from src.cloud import address
from src.cloud.address import AddressRefused, normalized, origin, reach

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "raw, protocol, stored",
    [
        ("https://api.openai.com/v1", "openai", "https://api.openai.com/v1"),
        ("  https://api.openai.com/v1/ ", "openai", "https://api.openai.com/v1"),
        ("https://API.OpenAI.com/v1", "openai", "https://api.openai.com/v1"),
        ("https://api.anthropic.com/v1/", "anthropic", "https://api.anthropic.com"),
        ("https://api.deepseek.com/anthropic", "anthropic", "https://api.deepseek.com/anthropic"),
        ("http://localhost:11434/v1", "openai", "http://localhost:11434/v1"),
        ("http://192.168.1.20:11434/v1", "openai", "http://192.168.1.20:11434/v1"),
        ("http://[::1]:1234/v1", "openai", "http://[::1]:1234/v1"),
        ("http://bureau.local:11434/v1", "openai", "http://bureau.local:11434/v1"),
    ],
)
def test_accepted(raw, protocol, stored):
    assert normalized(raw, protocol) == stored


@pytest.mark.parametrize(
    "raw, reason",
    [
        ("", address.INVALID),
        ("api.openai.com/v1", address.INVALID),
        ("ftp://api.openai.com", address.INVALID),
        ("file:///etc/passwd", address.INVALID),
        ("https://", address.INVALID),
        ("https://exa mple.com", address.INVALID),
        ("https://example.com:99999", address.INVALID),
        ("https://example.com/\r\nX-Evil: 1", address.INVALID),
        ("https://" + "a" * 600, address.INVALID),
        # IPv4 written another way: what it reaches cannot be read.
        ("http://127.1/v1", address.INVALID),
        ("http://2130706433/v1", address.INVALID),
        ("http://0x7f000001/v1", address.INVALID),
        ("https://user:pass@example.com/v1", address.CREDENTIALS),
        ("https://api.openai.com@evil.example/v1", address.CREDENTIALS),
        ("https://example.com/v1?api-key=abc", address.CREDENTIALS),
        ("https://example.com/v1#x", address.CREDENTIALS),
        ("http://api.openai.com/v1", address.CLEAR_TEXT),
        ("http://8.8.8.8/v1", address.CLEAR_TEXT),
        ("http://169.254.169.254/latest", address.FORBIDDEN),
        ("https://169.254.169.254/latest", address.FORBIDDEN),
        ("http://[fe80::1]/v1", address.FORBIDDEN),
        ("http://[::ffff:169.254.169.254]/v1", address.FORBIDDEN),
        ("http://0.0.0.0:11434/v1", address.FORBIDDEN),
        ("http://metadata.google.internal/v1", address.FORBIDDEN),
        ("http://[fd00:ec2::254]/v1", address.FORBIDDEN),
        ("http://[fd00:0ec2::254]/v1", address.FORBIDDEN),
        ("http://[fd00:ec2:0:0:0:0:0:254]/v1", address.FORBIDDEN),
        # An international name no HTTP library can ask for.
        ("https://xn--a.com/v1", address.INVALID),
    ],
)
def test_refused(raw, reason):
    with pytest.raises(AddressRefused) as refused:
        normalized(raw, "openai")
    assert refused.value.reason == reason


def test_a_key_belongs_to_a_scheme_a_host_and_a_port():
    assert origin("https://api.example.com/v1") == origin("https://api.example.com:443/v2")
    assert origin("https://api.example.com") != origin("http://api.example.com")
    assert origin("https://api.example.com") != origin("https://api.example.com:8443")
    assert origin("https://api.example.com") != origin("https://api.example.com.evil.net")


@pytest.mark.parametrize(
    "url, where",
    [
        ("http://localhost:1/v1", address.THIS_COMPUTER),
        ("http://127.0.0.1:1/v1", address.THIS_COMPUTER),
        ("http://100.101.102.103:11434/v1", address.LOCAL_NETWORK),
        ("http://studio.tail1234.ts.net/v1", address.LOCAL_NETWORK),
        ("http://[::1]:1/v1", address.THIS_COMPUTER),
        ("http://10.0.0.4/v1", address.LOCAL_NETWORK),
        ("http://bureau:11434/v1", address.LOCAL_NETWORK),
        ("https://api.openai.com/v1", address.INTERNET),
    ],
)
def test_what_an_address_reaches(url, where):
    assert reach(url) == where
