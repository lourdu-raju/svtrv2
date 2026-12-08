"""Literal display transcription -> billed reading.

The recognizer's job is deliberately narrow: transcribe the digits the
register actually lights, left to right, leading zeros included, no
decimal point.  That string is a property of the *glass*.  Everything else
-- where the decimal sits, whether leading zeros are shown, whether the
fractional digit is billed -- is a property of the *meter model* and the
*billing convention*, and lives here.

Why the split matters
---------------------
Training a network against targets that disagree about convention teaches
it to hedge.  Training it on the literal display and converting afterwards
means one set of weights serves every convention, and a convention change
is a config edit rather than a retrain.  It also makes errors attributable:
a wrong digit is a vision failure, a misplaced decimal is a registry
failure, and the two stop being confounded in one exact-match number.

Fractional digits are *not* recoverable from the image when the glass does
not render the decimal point -- a 7-digit register may bill as
``6 integer + 1 fractional`` even though the display shows no ``.``.  The
count therefore comes from a per-meter registry; ``FRACTION_BY_DIGITS`` is
a last-resort fallback fitted to observed distributions.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

# Fallback fractional-digit count, keyed by how many digits the display
# shows.  Fitted from the labelled sets: a 7-digit register reads as 6
# integer + 1 fractional, a 6-digit register is all integer.  Override per
# meter model via the registry argument wherever a real one exists.
FRACTION_BY_DIGITS: dict[int, int] = {6: 0, 7: 1, 8: 1}
DEFAULT_FRACTION = 0


def digits_only(text: str) -> str:
    """Drop everything that is not a digit (``'4549.4'`` -> ``'45494'``)."""
    return "".join(c for c in text if c.isdigit())


def strip_leading_zeros(digits: str) -> str:
    """``'0045494'`` -> ``'45494'``.  An all-zero register reads ``'0'``."""
    stripped = digits.lstrip("0")
    return stripped if stripped else ("0" if digits else "")


def fraction_for(literal: str, registry_value: int | None = None) -> int:
    """How many trailing digits of this display are fractional.

    A registry entry always wins; the digit-count fallback applies only
    when the caller has nothing better.
    """
    if registry_value is not None:
        return max(0, int(registry_value))
    return FRACTION_BY_DIGITS.get(len(literal), DEFAULT_FRACTION)


def to_reading(
    literal: str,
    frac: int | None = None,
    registry_value: int | None = None,
) -> str:
    """Literal display digits -> billed reading.

    ``'0045494'`` with one fractional digit becomes ``'4549.4'``: leading
    zeros drop from the integer part, the fractional digits keep theirs.
    """
    d = digits_only(literal)
    if not d:
        return ""
    # A model trained with decimal labels emits the '.' itself; where it
    # did, its position is read off the glass and beats any digit-count
    # guess.
    if frac is None and registry_value is None and "." in literal:
        frac = len(digits_only(literal.rsplit(".", 1)[1]))
    n = fraction_for(d, registry_value) if frac is None else max(0, int(frac))
    if n <= 0:
        return strip_leading_zeros(d)
    if n >= len(d):
        # More fractional digits than the display has -- treat the whole
        # register as the fraction rather than inventing an integer part.
        return "0." + d.rjust(n, "0")
    return strip_leading_zeros(d[:-n]) + "." + d[-n:]


def integer_part(reading: str) -> str:
    """``'4549.4'`` -> ``'4549'``; ``'5269'`` -> ``'5269'`` (zeros stripped)."""
    return strip_leading_zeros(digits_only(reading.split(".", 1)[0]))


def fraction_part(reading: str) -> str:
    """``'4549.4'`` -> ``'4'``; ``'5269'`` -> ``''``."""
    return digits_only(reading.split(".", 1)[1]) if "." in reading else ""


def match_report(
    pred_literal: str,
    gt_reading: str,
    registry_value: int | None = None,
) -> dict[str, bool]:
    """Compare a literal prediction against a ground-truth billed reading.

    Reports several policies side by side instead of collapsing to one
    number, because the labelled sets do not agree on a single convention
    and a single exact-match figure hides which one is actually failing:

    ``integer``  the integer part matches after stripping leading zeros.
                 This is the only comparison every labelled set supports,
                 so it is the number to trust across folders.
    ``full``     the whole reading matches, fractional digits included.
    ``digits``   the raw digit sequences match ignoring leading zeros and
                 the decimal point entirely -- the purely visual question,
                 free of any convention.
    ``literal``  the prediction equals the ground truth as written, which
                 is what a naive exact-match scorer measures, reported to
                 size the convention damage.
    """
    pred_l = digits_only(pred_literal)
    gt_d = digits_only(gt_reading)
    gt_frac = len(fraction_part(gt_reading))
    pred_reading = to_reading(
        pred_l,
        frac=gt_frac if "." in gt_reading else None,
        registry_value=registry_value,
    )
    return {
        "integer": integer_part(pred_reading) == integer_part(gt_reading),
        "full": pred_reading == gt_reading,
        "digits": strip_leading_zeros(pred_l) == strip_leading_zeros(gt_d),
        "literal": pred_literal == gt_reading,
    }


def measure_fraction_rule(
    pairs: Iterable[tuple[str, str]],
) -> dict[int, Counter]:
    """Fit ``FRACTION_BY_DIGITS`` from ``(literal, gt_reading)`` pairs.

    For each display length, counts how many trailing digits the ground
    truth treats as fractional.  Use this to replace the shipped fallback
    with the convention your own labels actually follow.
    """
    out: dict[int, Counter] = {}
    for literal, gt in pairs:
        d = digits_only(literal)
        if not d:
            continue
        out.setdefault(len(d), Counter())[len(fraction_part(gt))] += 1
    return out


def summarize(reports: list[dict[str, bool]]) -> dict[str, float]:
    """Mean of each match policy over a list of ``match_report`` results."""
    n = max(len(reports), 1)
    keys = ("integer", "full", "digits", "literal")
    return {k: sum(r[k] for r in reports) / n for k in keys}
