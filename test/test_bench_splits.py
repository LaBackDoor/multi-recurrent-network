"""Tests for the Informer ETT split borders (bench/data/splits.py).

Leakage-critical: valid window starts must leave room for both the L input
and the H target, the canonical ETTh1 stop is row 14,400 (not len(df)), and
the first val/test *target* indices must land exactly on the split boundary.
"""
import pytest

from bench.data.splits import informer_ett_borders


def test_etth_borders():
    b = informer_ett_borders(n=17420, L=336, H=96, freq="h")
    (tr_s, tr_e, tr_ft), (va_s, va_e, va_ft), (te_s, te_e, te_ft) = b
    assert (tr_s, tr_e) == (0, 8640)
    assert (va_s, va_e) == (8640 - 336, 8640 + 2880)
    assert (te_s, te_e) == (8640 + 2880 - 336, 8640 + 2880 + 2880)
    assert va_ft == 8640 and te_ft == 8640 + 2880  # first val/test target abs index
    assert te_e == 14400  # canonical stop, not len(df)
    assert list(range(tr_s, tr_e - 336 - 96 + 1))[-1] == 8208


def test_train_first_target_is_L_after_its_start():
    # For train the "first target" is L steps after its own start (== L, start=0).
    (tr_s, tr_e, tr_ft), _, _ = informer_ett_borders(n=17420, L=336, H=96, freq="h")
    assert tr_ft == tr_s + 336


def test_return_type_is_list_of_3_triples():
    b = informer_ett_borders(n=17420, L=336, H=96, freq="h")
    assert isinstance(b, list) and len(b) == 3
    for split in b:
        assert isinstance(split, tuple) and len(split) == 3


def test_ettm_freq_multiplies_unit_by_4():
    # ETTm variants use 12*30*24*4 as the base unit; n_val=n_test=unit//3.
    unit = 12 * 30 * 24 * 4  # 34560
    n_val = unit // 3  # 11520
    b = informer_ett_borders(n=unit + 2 * n_val, L=336, H=96, freq="m")
    (tr_s, tr_e, _), (va_s, va_e, va_ft), (te_s, te_e, te_ft) = b
    assert (tr_s, tr_e) == (0, unit)
    assert (va_s, va_e) == (unit - 336, unit + n_val)
    assert (te_s, te_e) == (unit + n_val - 336, unit + 2 * n_val)
    assert va_ft == unit and te_ft == unit + n_val
    assert te_e == 57600


def test_asserts_border2_within_n():
    # The canonical stop (border2s[-1]) must not exceed the available rows.
    with pytest.raises(AssertionError):
        informer_ett_borders(n=100, L=336, H=96, freq="h")
