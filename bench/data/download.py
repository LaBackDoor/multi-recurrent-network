"""Dataset fetch + SHA-256 verification (spec sec 4.1, §9.1).

Datasets are fetched from public GitHub mirrors and cached locally. The checksum
is the single source of truth: the ``ensure_*`` loaders return the cached path
untouched when it already matches, and only fetch when the file is missing or its
bytes fail verification. A post-fetch mismatch is a hard error (raises) rather
than a silent bad cache. The known-good hashes are recorded in data/README.md.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import socket
import urllib.request

#: SHA-256 of the canonical ETTh1.csv (17,420 data rows, 2,589,657 bytes).
SHA256_ETTH1 = "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066"

#: Raw ETTh1.csv from the ETDataset GitHub mirror.
ETTH1_URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv"

#: SHA-256 of the Oxford-Man RV panel MAN_data.csv (141,537 rows, 24,524,969 bytes).
#: Community mirror of a discontinued source -- this pin is the single point of
#: truth for provenance (spec §9.1).
SHA256_RV_PANEL = "c6be6c68280e9100ce734721a4c05bd557ec9009053ad7526fda20b6bd62851e"

#: Raw MAN_data.csv from the HARNet repo (Reisenhofer, Bayer & Hautsch 2022).
RV_PANEL_URL = "https://raw.githubusercontent.com/mdsunivie/HARNet/main/data/MAN_data.csv"

#: Offline build cache: the science supervisor pre-downloaded and sha-verified the
#: panel to this scratchpad path so the benchmark builds without network. Guarded
#: by ``os.path.exists`` in :func:`ensure_rv_panel`, so it is simply skipped
#: anywhere the file is absent (e.g. CI). Override with ``MRKAN_RV_LOCAL_SOURCE``.
RV_PANEL_LOCAL_SOURCE = os.environ.get(
    "MRKAN_RV_LOCAL_SOURCE",
    "/tmp/claude-1000/-home-resbears-projects-multi-recurrent-network/"
    "fd6693d9-74f0-4523-99d6-f199683f914c/scratchpad/MAN_data.csv",
)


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


def ensure_rv_panel(
    dest: str = "data/rv/MAN_data.csv",
    *,
    local_source: str | None = RV_PANEL_LOCAL_SOURCE,
    url: str = RV_PANEL_URL,
) -> str:
    """Ensure a checksum-verified Oxford-Man RV panel exists at ``dest`` (spec §9.1).

    Resolution order (network is often unavailable at build time, so a local copy
    is preferred over the mirror):

    1. If ``dest`` already exists and matches :data:`SHA256_RV_PANEL`, return it
       untouched (no copy, no network).
    2. Else if ``local_source`` is given and exists, copy it in and verify.
    3. Else download from ``url`` and verify.

    The fetch is atomic (temp path -> verify -> rename), so a failed or corrupt
    fetch never leaves a partial file that later reads would trust. A checksum
    mismatch is a hard error.

    Args:
        dest: Destination cache path (gitignored ``data/rv/``).
        local_source: Optional pre-fetched CSV to copy instead of downloading;
            defaults to the offline build cache (:data:`RV_PANEL_LOCAL_SOURCE`).
            Ignored when the path does not exist.
        url: Mirror to download from when no valid local copy is available.

    Returns:
        The path to the verified file (``dest``).

    Raises:
        ValueError: If the copied/downloaded file fails checksum verification.
    """
    if os.path.exists(dest) and _sha256(dest) == SHA256_RV_PANEL:
        return dest

    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    tmp = dest + ".tmp"
    if local_source and os.path.exists(local_source):
        shutil.copyfile(local_source, tmp)
        origin = local_source
    else:
        socket.setdefaulttimeout(120)
        urllib.request.urlretrieve(url, tmp)
        origin = url

    actual = _sha256(tmp)
    if actual != SHA256_RV_PANEL:
        os.remove(tmp)
        raise ValueError(
            f"RV panel checksum mismatch after fetch from {origin}: "
            f"expected {SHA256_RV_PANEL}, got {actual}"
        )
    os.replace(tmp, dest)
    return dest
