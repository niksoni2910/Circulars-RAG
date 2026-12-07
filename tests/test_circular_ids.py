"""Tests for exact circular-number keys."""


import pytest

from pageindex_rag.common.circular_ids import circular_keys


@pytest.mark.parametrize("text, keys", [
    ("What does OC 39 say?", {"39"}),
    ("RuPay OC039 reset", {"39"}),
    ("NPCI/RuPay/OC-39/FY 25-26", {"39"}),
    ("NPCI/UPI/OC No. 193 A/2024-25", {"193A"}),
    ("OC 193a", {"193A"}),
    ("NPCI/UPI/OC — 76C/2025-26", {"76C"}),
    ("Circular No. 15", {"15"}),
    ("Does OC 39 a circular apply?", {"39"}),  # a lone small "a" is a word, not a suffix
    ("Compare OC 76A with OC 76C", {"76A", "76C"}),
    ("rupay - oc050 - insurance program_3919.pdf", {"50"}),  # the download id is not a number
    ("the OC is 12", set()),
    ("NPCI/UPI/2019-20/0C/76", {"76"}),  # OCR read "OC" as "0C"
    ("NPCI/UPI/OC/161/2022-23", {"161"}),
    ("NPCI/UPI/2023-24/OC.163A", {"163A"}),
    ("stored at 10C", set()),  # a temperature, not "0C"
])
def test_circular_keys(text, keys):
    assert circular_keys(text) == keys
