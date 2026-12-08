"""CTC codec, label-to-reading convention, match_report."""

from __future__ import annotations

import numpy as np

from svtrv2.decoding.codec import CTCCodec, is_valid_label
from svtrv2.decoding.postprocess import (
    digits_only,
    fraction_part,
    integer_part,
    match_report,
    strip_leading_zeros,
    to_reading,
)


def test_ctc_decode_keeps_blank_separated_repeats():
    codec = CTCCodec()
    # 1, blank, 1 collapses to "11", not "1".
    idx = [codec.c2i["1"], codec.blank, codec.c2i["1"]]
    assert codec.decode(idx) == "11"


def test_codec_roundtrip():
    codec = CTCCodec()
    text = "012345"
    idx = codec.encode(text)
    assert all(i != codec.blank for i in idx)
    # Insert blanks between characters so CTC decode recovers the string.
    spaced = []
    for i in idx:
        spaced.extend([i, codec.blank])
    assert codec.decode(spaced) == text


def test_decode_with_conf_reports_the_weakest_digit():
    codec = CTCCodec()
    log_probs = np.full((4, codec.num_classes), np.log(0.01))
    log_probs[0, codec.c2i["1"]] = np.log(0.9)
    log_probs[1, codec.blank] = np.log(0.95)
    log_probs[2, codec.c2i["2"]] = np.log(0.5)
    log_probs[3, codec.blank] = np.log(0.95)
    text, conf, per_char = codec.decode_with_conf(log_probs)
    assert text == "12"
    assert 0.49 < conf < 0.51
    assert len(per_char) == 2


def test_label_validation():
    assert is_valid_label("01234")
    assert is_valid_label("0.5")
    assert not is_valid_label("")
    assert not is_valid_label("abc")


def test_strip_leading_zeros_keeps_an_all_zero_register_readable():
    assert strip_leading_zeros("00000") == "0"
    assert strip_leading_zeros("") == ""
    assert strip_leading_zeros("0045") == "45"


def test_to_reading_places_the_decimal_from_the_fraction_count():
    assert to_reading("0045494", frac=1) == "4549.4"
    assert to_reading("00000") == "0"
    assert to_reading("0045494", frac=0) == "45494"


def test_to_reading_handles_more_fraction_than_digits():
    assert to_reading("12", frac=4) == "0.0012"


def test_integer_and_fraction_parts():
    assert integer_part("4549.4") == "4549"
    assert fraction_part("4549.4") == "4"
    assert integer_part("5269") == "5269"
    assert fraction_part("5269") == ""


def test_match_report_separates_reading_from_formatting():
    report = match_report("005269", "5269")
    assert report["digits"] is True
    assert report["integer"] is True
    assert report["literal"] is False
