"""Record types the data layer passes around."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MeterSample:
    """One image + label + the physical-meter id it belongs to.

    ``meter_id`` is what the group-split keys off: every photo of one meter
    stays in one split so that near-duplicate repeat photos do not sit in
    train and val simultaneously.
    """

    fname: str
    label: str
    meter_id: str
