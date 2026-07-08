"""ETTh1 fetch + SHA-256 verification (spec sec 4.1).

The dataset is fetched from the ETDataset GitHub mirror and cached locally. The
checksum is the single source of truth: ``ensure_etth1`` returns the cached path
untouched when it already matches, and only downloads when the file is missing
or its bytes fail verification. A post-download mismatch is a hard error (raises)
rather than a silent bad cache. The known-good hash is recorded in data/README.md.
"""
from __future__ import annotations

import hashlib
import os
import socket
import urllib.request

#: SHA-256 of the canonical ETTh1.csv (17,420 data rows, 2,589,657 bytes).
SHA256_ETTH1 = "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066"

#: Raw ETTh1.csv from the ETDataset GitHub mirror.
ETTH1_URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv"


def _sha256(path: str) -> str:
    """Return the hex SHA-256 of a file, read in 1 MiB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_etth1(dest: str = "data/ett/ETTh1.csv") -> str:
    """Ensure a checksum-verified ETTh1.csv exists at ``dest`` and return its path.

    If ``dest`` already exists and matches :data:`SHA256_ETTH1`, it is returned
    untouched (no network access). Otherwise the file is downloaded from
    :data:`ETTH1_URL` and re-verified; a mismatch raises ``ValueError``.

    Args:
        dest: Destination cache path.

    Returns:
        The path to the verified file (``dest``).

    Raises:
        ValueError: If the downloaded file fails checksum verification.
    """
    if os.path.exists(dest) and _sha256(dest) == SHA256_ETTH1:
        return dest

    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    # Atomic: download to a temp path, verify, then rename -- a failed fetch
    # never leaves a partial file at ``dest`` that later reads would trust.
    tmp = dest + ".tmp"
    socket.setdefaulttimeout(120)
    urllib.request.urlretrieve(ETTH1_URL, tmp)

    actual = _sha256(tmp)
    if actual != SHA256_ETTH1:
        os.remove(tmp)
        raise ValueError(
            f"ETTh1 checksum mismatch after download from {ETTH1_URL}: "
            f"expected {SHA256_ETTH1}, got {actual}"
        )
    os.replace(tmp, dest)
    return dest
