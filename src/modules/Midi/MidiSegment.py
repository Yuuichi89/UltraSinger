from dataclasses import dataclass


@dataclass
class MidiSegment:
  note: str
  start: float
  end: float
  word: str
  is_phrase_end: bool = False
  is_line_end: bool = False
  # A rap note: only its rhythm counts, not its pitch
  is_rap: bool = False
