
import pandas as pd
import tldextract
from pathlib import Path
from urllib.parse import urlsplit

PROJECT = Path(__file__).resolve().parent.parent

train = pd.read_csv(PROJECT / "dataset" / "train.csv")
test = pd.read_csv(PROJECT / "dataset" / "test.csv")

# Use the bundled public suffix list without a network request
extractor = tldextract.TLDExtract(
    suffix_list_urls=()
)

def get_domain(url):
    url = str(url)

    if "://" not in url:
        url = "http://" + url

    try:
        hostname = urlsplit(url).hostname or ""
    except ValueError:
        return ""

    result = extractor(hostname)

    if result.domain and result.suffix:
        return result.domain + "." + result.suffix

    return hostname.lower()

train["domain_group"] = train["URL"].map(get_domain)
test["domain_group"] = test["URL"].map(get_domain)

train_domains = set(train["domain_group"]) - {""}
test_domains = set(test["domain_group"]) - {""}

overlap = train_domains.intersection(test_domains)

test_overlap = test["domain_group"].isin(overlap).sum()

print("=== DOMAIN OVERLAP AUDIT ===")

print("Train Domains:", len(train_domains))
print("Test Domains:", len(test_domains))
print("Overlapping Domains:", len(overlap))

print("Test URLs sharing train domains:", test_overlap)

print(
    "Affected Test URLs (%):",
    round(test_overlap / len(test) * 100, 2)
)

print(
    "Invalid Train Hostnames:",
    (train["domain_group"] == "").sum()
)

print(
    "Invalid Test Hostnames:",
    (test["domain_group"] == "").sum()
)
