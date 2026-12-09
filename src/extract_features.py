
import pandas as pd
import ipaddress
from pathlib import Path
from urllib.parse import urlsplit, parse_qsl

PROJECT = Path(__file__).resolve().parent.parent
INPUT = PROJECT / "dataset" / "cleaned_urls.csv"
OUTPUT = PROJECT / "dataset" / "url_features.csv"

SUSPICIOUS_WORDS = [
    "login", "verify", "update", "account",
    "password", "secure", "confirm", "bank"
]

def extract_features(url):
    url = str(url).strip()
    lower = url.lower()

    # Parse without visiting the website
    parse_url = url if "://" in url else "http://" + url

    try:
        parts = urlsplit(parse_url)
        host = (parts.hostname or "").lower()
        path = parts.path
        query = parts.query
    except ValueError:
        host, path, query = "", "", ""

    try:
        is_ip = int(bool(host) and
                    isinstance(ipaddress.ip_address(host),
                               (ipaddress.IPv4Address,
                                ipaddress.IPv6Address)))
    except ValueError:
        is_ip = 0

    length = max(len(url), 1)
    digits = sum(c.isdigit() for c in url)
    letters = sum(c.isalpha() for c in url)
    special = length - digits - letters

    return {
        "URLLength": len(url),
        "HostnameLength": len(host),
        "PathLength": len(path),
        "QueryLength": len(query),
        "HostnameDotCount": host.count("."),
        "HostnameHyphenCount": host.count("-"),
        "DigitCount": digits,
        "LetterCount": letters,
        "DigitRatio": digits / length,
        "SpecialCharCount": special,
        "SpecialCharRatio": special / length,
        "AtCount": url.count("@"),
        "QuestionMarkCount": url.count("?"),
        "AmpersandCount": url.count("&"),
        "EqualsCount": url.count("="),
        "HyphenCount": url.count("-"),
        "SlashCount": url.count("/"),
        "PercentCount": url.count("%"),
        "IsHTTPS": int(parts.scheme.lower() == "https") if host else 0,
        "IsDomainIP": is_ip,
        "HasSuspiciousWord": int(
            any(word in lower for word in SUSPICIOUS_WORDS)
        ),
        "QueryParamCount": len(
            parse_qsl(query, keep_blank_values=True)
        ),
        "PathDepth": len([p for p in path.split("/") if p]),
        "HasValidHostname": int(bool(host))
    }

df = pd.read_csv(INPUT)

features = pd.DataFrame(
    [extract_features(url) for url in df["URL"]]
)

features.insert(0, "URL", df["URL"].values)
features["label"] = df["label"].values

features.to_csv(OUTPUT, index=False)

print("Total URLs:", len(features))
print("Total Feature Columns:", len(features.columns) - 2)
print("Missing Values:", features.isna().sum().sum())
print("Output File:", OUTPUT)
print(features.head())
