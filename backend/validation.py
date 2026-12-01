
from urllib.parse import urlsplit
import ipaddress


def validate_url(url):

    if not isinstance(url, str):

        return False, "Input URL harus berupa teks."

    url = url.strip()

    if not url:

        return False, "URL tidak boleh kosong."

    if len(url) > 2048:

        return False, "URL terlalu panjang."

    if any(ord(char) < 32 for char in url):

        return False, "URL mengandung karakter tidak valid."

    try:

        parsed = urlsplit(url)

        if parsed.scheme.lower() not in ["http", "https"]:

            return False, "URL harus menggunakan HTTP atau HTTPS."

        if not parsed.hostname:

            return False, "Nama domain tidak ditemukan."

        if parsed.username or parsed.password:

            return False, "URL dengan kredensial tidak diizinkan."

        # Periksa format IP jika hostname berupa IP
        try:
            ipaddress.ip_address(parsed.hostname)
        except ValueError:
            pass

        # Memeriksa format port
        _ = parsed.port

        return True, "URL valid."

    except ValueError:

        return False, "Format URL tidak valid."
