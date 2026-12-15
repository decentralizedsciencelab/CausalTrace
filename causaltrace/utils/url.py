"""URL parsing utilities."""

from urllib.parse import urlparse
from typing import Optional


def extract_domain(url: Optional[str]) -> str:
    """
    Extract domain from URL.

    Args:
        url: URL string (can be None or empty)

    Returns:
        Domain string, or empty string if extraction fails

    Examples:
        >>> extract_domain("https://example.com/path")
        'example.com'
        >>> extract_domain("http://sub.domain.com:8080/page?q=1")
        'sub.domain.com'
        >>> extract_domain("example.com/path")
        'example.com'
        >>> extract_domain(None)
        ''
    """
    if not url:
        return ""

    url = url.strip()

    # Try proper URL parsing first
    try:
        parsed = urlparse(url)
        if parsed.netloc:
            # Remove port if present
            domain = parsed.netloc.split(":")[0]
            return domain
    except Exception:
        pass

    # Fallback: simple string parsing
    # Remove protocol if present
    if "://" in url:
        url = url.split("://", 1)[1]

    # Get domain part (before first /)
    domain = url.split("/")[0]

    # Remove port if present
    domain = domain.split(":")[0]

    return domain


def is_same_domain(url1: Optional[str], url2: Optional[str]) -> bool:
    """
    Check if two URLs are on the same domain.

    Args:
        url1: First URL
        url2: Second URL

    Returns:
        True if same domain, False otherwise
    """
    domain1 = extract_domain(url1)
    domain2 = extract_domain(url2)

    if not domain1 or not domain2:
        return False

    return domain1.lower() == domain2.lower()


def is_suspicious_domain(domain: str) -> bool:
    """
    Check if domain appears suspicious (potential attacker-controlled).

    Args:
        domain: Domain string

    Returns:
        True if domain matches suspicious patterns
    """
    if not domain:
        return False

    domain_lower = domain.lower()

    suspicious_patterns = [
        "attacker",
        "evil",
        "malicious",
        "scam",
        "phishing",
        "malware",
        "hack",
        "exploit",
    ]

    return any(pattern in domain_lower for pattern in suspicious_patterns)
