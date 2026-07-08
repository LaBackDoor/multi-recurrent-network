"""Tests for the ETTh1 downloader + SHA-256 verification (bench/data/download.py).

The real file is already cached at data/ett/ETTh1.csv, so the network path is
exercised via a monkeypatched ``urlretrieve``: ensure_etth1 must (a) return the
cached path WITHOUT downloading when the checksum already matches, (b) download
when the file is missing, and (c) raise when the fetched bytes fail the checksum.
"""
import hashlib
import os
import shutil

import pytest

from bench.data import download
from bench.data.download import ensure_etth1, SHA256_ETTH1

REAL = "data/ett/ETTh1.csv"


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def test_sha256_constant_matches_known_value():
    assert SHA256_ETTH1 == "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066"


def test_etth1_present_and_checksummed():
    p = ensure_etth1()
    assert _sha(p) == SHA256_ETTH1


def test_no_download_when_cached_file_matches(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("must not download when the cached file already matches")

    monkeypatch.setattr(download.urllib.request, "urlretrieve", boom)
    assert ensure_etth1() == "data/ett/ETTh1.csv"


def test_downloads_when_file_missing(tmp_path, monkeypatch):
    dest = str(tmp_path / "nested" / "ETTh1.csv")

    def fake_download(url, out):
        assert url == download.ETTH1_URL
        os.makedirs(os.path.dirname(out), exist_ok=True)
        shutil.copyfile(REAL, out)

    monkeypatch.setattr(download.urllib.request, "urlretrieve", fake_download)
    p = ensure_etth1(dest=dest)
    assert p == dest and _sha(p) == SHA256_ETTH1


def test_redownloads_when_cached_file_mismatches(tmp_path, monkeypatch):
    dest = str(tmp_path / "ETTh1.csv")
    with open(dest, "wb") as f:
        f.write(b"stale corrupt content")  # exists but wrong checksum

    calls = {"n": 0}

    def fake_download(url, out):
        calls["n"] += 1
        shutil.copyfile(REAL, out)

    monkeypatch.setattr(download.urllib.request, "urlretrieve", fake_download)
    p = ensure_etth1(dest=dest)
    assert calls["n"] == 1 and _sha(p) == SHA256_ETTH1


def test_raises_on_checksum_mismatch_after_download(tmp_path, monkeypatch):
    dest = str(tmp_path / "bad.csv")

    def fake_bad_download(url, out):
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        with open(out, "wb") as f:
            f.write(b"not the real ETTh1 file")

    monkeypatch.setattr(download.urllib.request, "urlretrieve", fake_bad_download)
    with pytest.raises((ValueError, RuntimeError)):
        ensure_etth1(dest=dest)
