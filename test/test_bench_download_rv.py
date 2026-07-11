"""Tests for the Oxford-Man RV panel loader (bench/data/download.py, spec §9.1).

The 24 MB panel is gitignored, so the real end-to-end checksum test uses the
science supervisor's pre-fetched copy and SKIPS when it is absent (e.g. CI without
network). The resolution/verification LOGIC (cache hit, local-copy, download,
mismatch) is exercised on small synthetic files with a monkeypatched sha, so it
runs everywhere.
"""
import hashlib
import os

import pytest

from bench.data import download
from bench.data.download import (
    RV_PANEL_LOCAL_SOURCE,
    RV_PANEL_URL,
    SHA256_RV_PANEL,
    ensure_rv_panel,
)


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def test_sha256_constant_matches_known_value():
    assert SHA256_RV_PANEL == (
        "c6be6c68280e9100ce734721a4c05bd557ec9009053ad7526fda20b6bd62851e"
    )


def test_url_points_at_harnet_mirror():
    assert RV_PANEL_URL == (
        "https://raw.githubusercontent.com/mdsunivie/HARNet/main/data/MAN_data.csv"
    )


def test_copy_from_local_source_yields_pinned_sha(tmp_path):
    """The required deliverable test: copying the pre-fetched panel reproduces the
    pinned sha. Skipped where the offline copy is unavailable (no data to verify)."""
    if not (RV_PANEL_LOCAL_SOURCE and os.path.exists(RV_PANEL_LOCAL_SOURCE)):
        pytest.skip("offline RV panel copy not present; nothing to verify")
    dest = str(tmp_path / "rv" / "MAN_data.csv")

    def boom(*a, **k):
        raise AssertionError("must not hit the network when a local copy exists")

    # Force the local-copy branch: no network allowed.
    orig = download.urllib.request.urlretrieve
    download.urllib.request.urlretrieve = boom
    try:
        p = ensure_rv_panel(dest=dest, local_source=RV_PANEL_LOCAL_SOURCE)
    finally:
        download.urllib.request.urlretrieve = orig
    assert p == dest and _sha(p) == SHA256_RV_PANEL


def test_no_fetch_when_cached_file_matches(tmp_path, monkeypatch):
    """A cached file with the right sha is returned untouched -- no copy, no network."""
    content = b"pretend this is the panel\n"
    monkeypatch.setattr(download, "SHA256_RV_PANEL", hashlib.sha256(content).hexdigest())
    dest = tmp_path / "MAN_data.csv"
    dest.write_bytes(content)

    def boom(*a, **k):
        raise AssertionError("must not fetch when the cached file already matches")

    monkeypatch.setattr(download.urllib.request, "urlretrieve", boom)
    monkeypatch.setattr(download.shutil, "copyfile", boom)
    assert ensure_rv_panel(dest=str(dest), local_source=None) == str(dest)


def test_copies_from_local_source_when_dest_missing(tmp_path, monkeypatch):
    content = b"local panel bytes\n"
    monkeypatch.setattr(download, "SHA256_RV_PANEL", hashlib.sha256(content).hexdigest())
    src = tmp_path / "scratch" / "MAN_data.csv"
    src.parent.mkdir()
    src.write_bytes(content)
    dest = str(tmp_path / "rv" / "MAN_data.csv")

    def boom(*a, **k):
        raise AssertionError("must prefer the local source over the network")

    monkeypatch.setattr(download.urllib.request, "urlretrieve", boom)
    p = ensure_rv_panel(dest=dest, local_source=str(src))
    assert p == dest and _sha(p) == hashlib.sha256(content).hexdigest()


def test_downloads_when_no_local_source(tmp_path, monkeypatch):
    content = b"downloaded panel bytes\n"
    monkeypatch.setattr(download, "SHA256_RV_PANEL", hashlib.sha256(content).hexdigest())
    dest = str(tmp_path / "rv" / "MAN_data.csv")
    calls = {"n": 0}

    def fake_download(url, out):
        calls["n"] += 1
        assert url == RV_PANEL_URL
        with open(out, "wb") as f:
            f.write(content)

    monkeypatch.setattr(download.urllib.request, "urlretrieve", fake_download)
    p = ensure_rv_panel(dest=dest, local_source=None)
    assert calls["n"] == 1 and _sha(p) == hashlib.sha256(content).hexdigest()


def test_raises_on_checksum_mismatch_after_fetch(tmp_path, monkeypatch):
    dest = str(tmp_path / "bad.csv")

    def fake_bad_download(url, out):
        with open(out, "wb") as f:
            f.write(b"not the real panel")

    monkeypatch.setattr(download.urllib.request, "urlretrieve", fake_bad_download)
    with pytest.raises(ValueError, match="checksum mismatch"):
        ensure_rv_panel(dest=dest, local_source=None)
    assert not os.path.exists(dest + ".tmp") and not os.path.exists(dest)
