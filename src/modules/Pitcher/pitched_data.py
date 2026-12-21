"""Pitched data"""
from dataclasses import dataclass
from typing import Optional

from dataclasses_json import dataclass_json


@dataclass_json
@dataclass
class PitchedData:
    """Pitched data from crepe"""

    times: list[float]
    frequencies: list[float]
    confidence: list[float]
    # Loudness (dB) of the audio around every frame
    loudness: Optional[list[float]] = None
