
import re
import math
import ipaddress

from collections import Counter
from urllib.parse import urlsplit, parse_qsl

import tldextract


# ==========================================
# 1. KONFIGURASI TLD
# ==========================================

# Daftar operasional TLD yang dianggap umum
# untuk implementasi PhishGuard AI.
# Ini bukan penilaian apakah domain aman.

POPULAR_TLDS = {
    "com", "org", "net", "edu", "gov",
    "mil", "int", "co", "io", "id",
    "uk", "de", "jp", "au", "ca"
}


# Gunakan Public Suffix List tanpa
# mengunduh daftar baru setiap pemrosesan.

extractor = tldextract.TLDExtract(
    suffix_list_urls=(),
    include_psl_private_domains=True
)


# ==========================================
# 2. SUSPICIOUS FILE EXTENSIONS
# ==========================================

SUSPICIOUS_EXTENSIONS = {
    ".exe", ".zip", ".rar", ".7z",
    ".scr", ".bat", ".cmd", ".msi",
    ".apk", ".dmg", ".iso", ".js"
}


# ==========================================
# 3. SHANNON ENTROPY
# ==========================================

def calculate_entropy(text):

    if not text:
        return 0.0

    counts = Counter(text)

    entropy = 0.0

    length = len(text)

    for count in counts.values():

        probability = count / length

        entropy -= probability * math.log2(probability)

    return entropy


# ==========================================
# 4. EKSTRAKSI FITUR URL
# ==========================================

def extract_features(url):

    if not isinstance(url, str) or not url.strip():
        raise ValueError("URL tidak boleh kosong.")

    url = url.strip()

    # Menangani URL tanpa scheme
    normalized_url = (
        url if "://" in url
        else "http://" + url
    )

    parsed = urlsplit(normalized_url)

    hostname = (parsed.hostname or "").lower()

    if not hostname:
        raise ValueError("Hostname tidak ditemukan.")

    # Mengambil informasi domain
    try:

        ipaddress.ip_address(hostname)

        is_ip = 1

        domain_name = hostname
        subdomain_count = 0
        suffix = ""

    except ValueError:

        is_ip = 0

        result = extractor(hostname)

        domain_name = result.domain

        suffix = result.suffix

        subdomains = [
            item for item in result.subdomain.split(".")
            if item
        ]

        subdomain_count = len(subdomains)

        if not domain_name:
            domain_name = hostname.split(".")[0]

    # ======================================
    # FEATURE 1: URL LENGTH
    # ======================================

    url_length = len(url)

    # ======================================
    # FEATURE 2: IP ADDRESS
    # ======================================

    has_ip_address = is_ip

    # ======================================
    # FEATURE 3: DOT COUNT
    # ======================================

    dot_count = url.count(".")

    # ======================================
    # FEATURE 4: HTTPS FLAG
    # ======================================

    https_flag = int(parsed.scheme.lower() == "https")

    # ======================================
    # FEATURE 5: URL ENTROPY
    # ======================================

    url_entropy = calculate_entropy(url)

    # ======================================
    # FEATURE 6: TOKEN COUNT
    # ======================================

    tokens = re.findall(r"[A-Za-z0-9]+", url)

    token_count = len(tokens)

    # ======================================
    # FEATURE 7: SUBDOMAIN COUNT
    # ======================================

    # Sudah dihitung menggunakan tldextract

    # ======================================
    # FEATURE 8: QUERY PARAMETER COUNT
    # ======================================

    query_params = parse_qsl(
        parsed.query,
        keep_blank_values=True
    )

    query_param_count = len(query_params)

    # ======================================
    # FEATURE 9: TLD LENGTH
    # ======================================

    tld_length = len(suffix)

    # ======================================
    # FEATURE 10: PATH LENGTH
    # ======================================

    path_length = len(parsed.path)

    # ======================================
    # FEATURE 11: HYPHEN IN DOMAIN
    # ======================================

    has_hyphen_in_domain = int(
        "-" in domain_name
    )

    # ======================================
    # FEATURE 12: NUMBER OF DIGITS
    # ======================================

    number_of_digits = sum(
        char.isdigit() for char in url
    )

    # ======================================
    # FEATURE 13: TLD POPULARITY
    # ======================================

    last_suffix = suffix.split(".")[-1] if suffix else ""

    tld_popularity = int(
        last_suffix in POPULAR_TLDS
    )

    # ======================================
    # FEATURE 14: SUSPICIOUS EXTENSION
    # ======================================

    path_lower = parsed.path.lower()

    suspicious_file_extension = int(
        any(
            path_lower.endswith(ext)
            for ext in SUSPICIOUS_EXTENSIONS
        )
    )

    # ======================================
    # FEATURE 15: DOMAIN NAME LENGTH
    # ======================================

    domain_name_length = len(domain_name)

    # ======================================
    # FEATURE 16: PERCENTAGE NUMERIC CHARS
    # ======================================

    percentage_numeric_chars = (
        number_of_digits / max(url_length, 1)
    ) * 100

    # ======================================
    # MENGEMBALIKAN SELURUH FITUR
    # ======================================

    return {

        "url_length": url_length,

        "has_ip_address": has_ip_address,

        "dot_count": dot_count,

        "https_flag": https_flag,

        "url_entropy": url_entropy,

        "token_count": token_count,

        "subdomain_count": subdomain_count,

        "query_param_count": query_param_count,

        "tld_length": tld_length,

        "path_length": path_length,

        "has_hyphen_in_domain": has_hyphen_in_domain,

        "number_of_digits": number_of_digits,

        "tld_popularity": tld_popularity,

        "suspicious_file_extension": suspicious_file_extension,

        "domain_name_length": domain_name_length,

        "percentage_numeric_chars": percentage_numeric_chars

    }
