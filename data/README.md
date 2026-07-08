# Benchmark datasets

Datasets are cached locally and **gitignored** (see repo `.gitignore`). Each is
verified by SHA-256 before use; the harness refuses to run on an unverified file.

## ETTh1 (Electricity Transformer Temperature, hourly)

- **Cache path:** `data/ett/ETTh1.csv`
- **Source:** ETDataset (Zhou et al., Informer, AAAI 2021)
- **Shape:** 17,420 data rows, columns `date,HUFL,HULL,MUFL,MULL,LUFL,LULL,OT`
  (7 variates), hourly 2016-07-01 -> 2018-06-26
- **Size:** 2,589,657 bytes
- **SHA-256:** `f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066`

### Fetch command

The harness fetches and verifies automatically:

```bash
uv run python -c "from bench.data.download import ensure_etth1; print(ensure_etth1())"
```

Equivalent manual fetch + verification:

```bash
mkdir -p data/ett
curl -L -o data/ett/ETTh1.csv \
  https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv
sha256sum data/ett/ETTh1.csv
# expected: f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066
```
