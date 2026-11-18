"""Corrects the transcription of a song with its known lyrics"""

import copy
import re
import statistics
import unicodedata
from dataclasses import dataclass
from typing import Callable, Optional

import Levenshtein

from modules.Speech_Recognition.TranscribedData import TranscribedData
from modules.console_colors import ULTRASINGER_HEAD, blue_highlighted, red_highlighted

# The lyrics are only used if at least this share of their words is found in the transcription.
# Otherwise they most likely belong to another song or another version of the song.
MIN_LYRICS_COVERAGE = 0.5
# Transcribed words that are not part of the lyrics are kept if at least this many of them
# follow each other (e.g. a chorus that the lyrics do not repeat), shorter ones are mishearings
MIN_UNKNOWN_PASSAGE = 6

# Synced lyrics belong to this recording if at least this share of their lines starts
# within SYNC_TOLERANCE seconds of where the line was found in the audio
MIN_SYNCED_SHARE = 0.7
SYNC_TOLERANCE = 0.75
# A line that was found further than this (seconds) from its time stamp is aligned once more
MAX_LINE_DEVIATION = 0.3
# The line is then searched this many seconds around the time span given by the time stamps,
# in a window of at most MAX_WINDOW seconds
WINDOW_MARGIN = 0.4
MAX_WINDOW = 30
# A line that the transcription did not hear and that is not found within this many seconds
# of its time stamp either (e.g. words of a language the models do not know) is placed there
MAX_UNHEARD_DEVIATION = 0.5
# Seconds per letter for such lines if the song has no other line to take the pace from
DEFAULT_PACE = 0.08

PHRASE_END_PUNCTUATION = (".", ",", ";", ":", "!", "?")
# The point after these does not end a phrase
ABBREVIATIONS = {"dr", "mr", "mrs", "ms", "st", "prof", "feat", "ft", "vs", "nr", "no", "mt"}
# Appended to the last word of every line of the lyrics, so that the following steps know the lines
LINE_END_MARK = "¶"
# Some lyrics sites replace letters with look-alikes from the Cyrillic alphabet to mark their texts
LOOKALIKES = str.maketrans("АВЕКМНОРСТУХаеорсухЅѕІіЈј", "ABEKMHOPCTYXaeopcyxSsIiJj")
# Share of Cyrillic letters without a Latin look-alike above which a text really is Cyrillic
MIN_CYRILLIC_SHARE = 0.05
TIME_STAMP = re.compile(r"^\s*\[(\d+):(\d+(?:[.:]\d+)?)\]")
TAG = re.compile(r"\[[^\]]*\]")
SECTION_LABEL = re.compile(
    r"^\W*(chorus|refrain|verse|strophe|bridge|intro|outro|hook|pre-chorus|interlude|instrumental|solo)\b"
    r"[\s\d\W]*(x\s*\d+|\d+\s*x)?\W*$",
    re.IGNORECASE,
)


@dataclass
class Lyrics:
    """The lyrics of a song"""

    # The words of every line
    lines: list[list[str]]
    # Synced lyrics (lrc format) only: when every line starts and when the next time stamp
    # follows it (seconds, None after the last time stamp)
    time_spans: Optional[list[tuple[float, Optional[float]]]] = None


@dataclass
class CorrectedTranscription:
    """A transcription with the words of the lyrics"""

    # The segments of the transcription with their corrected text
    segments: list[dict]
    # For every word of the segments its line in the lyrics, None for words the lyrics do not contain
    lines: list[Optional[int]]
    # For every word of the segments whether the transcription heard exactly this word
    heard: list[bool]


def parse_lyrics(text: str, convert_line: Callable[[str], str] = None) -> Lyrics:
    """Split lyrics into their lines and words, without tags like [Chorus].

    convert_line: Applied to the text of every line, e.g. to write numbers as words
    """
    lines = []
    starts = []
    time_stamps = []
    for line in __replace_lookalikes(text).splitlines():
        start = None
        time_stamp = TIME_STAMP.match(line)
        if time_stamp:
            start = int(time_stamp.group(1)) * 60 + float(time_stamp.group(2).replace(":", "."))
            time_stamps.append(start)

        line = TAG.sub(" ", line).strip()
        if not line or SECTION_LABEL.match(line):
            continue
        if convert_line is not None:
            line = convert_line(line)
        words = [word for word in line.split() if normalize_word(word)]
        if words:
            lines.append(words)
            starts.append(start)

    time_spans = None
    if lines and None not in starts:
        time_spans = [(start, min((time for time in time_stamps if time > start), default=None)) for start in starts]
    return Lyrics(lines, time_spans)


def __replace_lookalikes(text: str) -> str:
    """Replace Cyrillic letters that only stand in for Latin ones in a text in Latin script"""
    letters = [char for char in text if char.isalpha()]
    cyrillic_only = [char for char in letters
                     if "CYRILLIC" in unicodedata.name(char, "") and char.translate(LOOKALIKES) == char]
    if len(cyrillic_only) > MIN_CYRILLIC_SHARE * len(letters):
        return text
    return text.translate(LOOKALIKES)


def is_phrase_end(word: str) -> bool:
    """Whether a word is followed by a punctuation mark, also within quotation marks or brackets"""
    word = word.rstrip().rstrip("\"'’”»)]")
    if word.endswith(".") and normalize_word(word) in ABBREVIATIONS:
        return False
    return word.endswith(PHRASE_END_PUNCTUATION)


def normalize_word(word: str) -> str:
    """Reduce a word to its lower case letters and digits, so that different spellings match"""
    word = unicodedata.normalize("NFKD", word.lower())
    return "".join(char for char in word if char.isalnum())


def correct_transcription(segments: list[dict], lyrics: Lyrics) -> CorrectedTranscription | None:
    """Replace the transcribed text of the segments with the words of the lyrics.

    The transcription tells when which part of the lyrics is sung, the lyrics tell what
    is sung there. Passages that the lyrics do not contain keep their transcribed text.

    Returns None if the lyrics do not fit the transcription.
    """
    transcribed = [(index, word) for index, segment in enumerate(segments)
                   for word in segment["text"].split() if normalize_word(word)]
    known = []
    for line_index, line in enumerate(lyrics.lines):
        for word_index, word in enumerate(line):
            if word_index == len(line) - 1:
                word += LINE_END_MARK
            known.append((line_index, word))
    if not transcribed or not known:
        return None

    # Aligns both texts as a whole. Matching the longest identical passages first instead
    # (like difflib does) pairs a chorus with the wrong one of its repetitions.
    operations = Levenshtein.opcodes(
        [normalize_word(word) for _, word in transcribed],
        [normalize_word(word) for _, word in known],
    )
    coverage = sum(k2 - k1 for operation, _, _, k1, k2 in operations if operation == "equal") / len(known)
    if coverage < MIN_LYRICS_COVERAGE:
        print(f"{ULTRASINGER_HEAD} {red_highlighted('Lyrics do not fit the song')}"
              f" (only {coverage:.0%} of their words were heard), ignoring them")
        return None
    print(f"{ULTRASINGER_HEAD} Correcting transcription with the lyrics ({blue_highlighted(f'{coverage:.0%}')} of their words were heard)")

    words_per_segment = [[] for _ in segments]  # (word, line of the lyrics, heard)
    speed = __words_per_second(segments)
    line_segment = {}  # the segment that the latest word of a line of the lyrics went to

    for operation, t1, t2, k1, k2 in operations:
        if operation == "delete":
            if t2 - t1 >= MIN_UNKNOWN_PASSAGE:
                for index, word in transcribed[t1:t2]:
                    words_per_segment[index].append((word, None, True))
            continue

        for k in range(k1, k2):
            line_index, word = known[k]
            if operation == "insert":
                # Not heard at all: it belongs to the segment with the rest of its line
                before = transcribed[t1 - 1][0] if t1 > 0 else None
                after = transcribed[t1][0] if t1 < len(transcribed) else None
                if line_index in line_segment or after is None:
                    index = line_segment.get(line_index, before)
                elif before is None or before == after:
                    index = after
                else:
                    index = before if speed[before] < speed[after] else after
            else:
                # equal or replace: the transcribed words tell the segment
                index = transcribed[t1 + (k - k1) * (t2 - t1) // (k2 - k1)][0]
            words_per_segment[index].append((word, line_index, operation == "equal"))
            line_segment[line_index] = index

    corrected = CorrectedTranscription([], [], [])
    for segment, words in zip(segments, words_per_segment):
        if words:
            corrected.segments.append({**segment, "text": " ".join(word for word, _, _ in words)})
            corrected.lines.extend(line_index for _, line_index, _ in words)
            corrected.heard.extend(heard for _, _, heard in words)
    return corrected


def __words_per_second(segments: list[dict]) -> list[float]:
    """How densely the segments are filled with words"""
    return [len(segment["text"].split()) / max(segment["end"] - segment["start"], 0.1) for segment in segments]


def realign_to_synced_lyrics(
        transcribed_data: list[TranscribedData],
        corrected: CorrectedTranscription,
        lyrics: Lyrics,
        align: Callable[[list[dict]], list[TranscribedData]],
) -> list[TranscribedData]:
    """Use the time stamps of synced lyrics to repair lines that were aligned to the wrong place.

    The words of the lyrics were aligned within the segments of the transcription, which
    fails for lines that the transcription did not hear or assigned to the wrong segment.
    Such a line is aligned once more around its time stamp. The result is only taken
    if the words fit the audio there at least as well as before.

    transcribed_data: The aligned words of the corrected transcription
    align: Aligns the text of segments (text, start, end) to the audio
    """
    if lyrics.time_spans is None:
        return transcribed_data
    if len(transcribed_data) != len(corrected.lines):
        print(f"{ULTRASINGER_HEAD} Could not assign the aligned words to the lines of the lyrics, ignoring the time stamps")
        return transcribed_data

    words_of_line = {}
    for index, line in enumerate(corrected.lines):
        if line is not None:
            words_of_line.setdefault(line, []).append(index)

    deviations = {line: transcribed_data[words[0]].start - lyrics.time_spans[line][0]
                  for line, words in words_of_line.items()}
    # Only lines that the transcription heard tell whether the time stamps fit: the others
    # may be aligned to the wrong place, which is what the time stamps are needed for.
    # A video often starts a bit earlier or later than the recording the lyrics were synced to.
    heard_lines = {line for line, words in words_of_line.items()
                   if sum(corrected.heard[index] for index in words) > len(words) / 2}
    heard = [deviations[line] for line in heard_lines]
    if len(heard) < 2:
        return transcribed_data
    offset = statistics.median(heard)
    synced_share = sum(abs(deviation - offset) <= SYNC_TOLERANCE for deviation in heard) / len(heard)
    if synced_share < MIN_SYNCED_SHARE:
        print(f"{ULTRASINGER_HEAD} The time stamps of the lyrics do not fit this recording, ignoring them")
        return transcribed_data

    misplaced = [line for line, deviation in deviations.items() if abs(deviation - offset) > MAX_LINE_DEVIATION]
    segments = []
    for line in misplaced:
        start, end = lyrics.time_spans[line]
        start = max(start + offset - WINDOW_MARGIN, 0)
        end = start + MAX_WINDOW if end is None else min(end + offset + WINDOW_MARGIN, start + MAX_WINDOW)
        text = " ".join(transcribed_data[index].word.strip() for index in words_of_line[line])
        segments.append({"text": text, "start": start, "end": end})
    realigned = align(segments) if segments else []
    if len(realigned) != sum(len(words_of_line[line]) for line in misplaced):
        print(f"{ULTRASINGER_HEAD} Could not align the lines of the lyrics at their time stamps, ignoring the time stamps")
        return transcribed_data

    pace = __pace([[transcribed_data[index] for index in words_of_line[line]]
                   for line in heard_lines if line not in misplaced])
    transcribed_data = list(transcribed_data)
    repaired = 0
    position = 0
    for line in misplaced:
        words = [transcribed_data[index] for index in words_of_line[line]]
        candidates = realigned[position:position + len(words)]
        position += len(words)

        start, end = lyrics.time_spans[line]
        if line in heard_lines:
            # Both places are possible: take the one where the words fit the audio better
            if __confidence(candidates) < __confidence(words):
                continue
        elif abs(candidates[0].start - (start + offset)) > MAX_UNHEARD_DEVIATION:
            candidates = __place_at_pace(words, start + offset, None if end is None else end + offset, pace)

        repaired += 1
        for index, word, candidate in zip(words_of_line[line], words, candidates):
            candidate = copy.copy(candidate)
            candidate.word = word.word
            candidate.is_word_end = word.is_word_end
            transcribed_data[index] = candidate

    print(f"{ULTRASINGER_HEAD} Time stamps of the lyrics: {blue_highlighted(str(repaired))} of "
          f"{len(words_of_line)} lines were moved to their time stamp")
    return transcribed_data


def __letters(word: TranscribedData) -> int:
    return max(len(normalize_word(word.word)), 1)


def __pace(lines: list[list[TranscribedData]]) -> float:
    """Seconds that the song takes per letter, measured on lines with a reliable timing"""
    paces = []
    for words in lines:
        letters = sum(__letters(word) for word in words[:-1])
        if letters > 0 and words[-1].start > words[0].start:
            paces.append((words[-1].start - words[0].start) / letters)
    return statistics.median(paces) if paces else DEFAULT_PACE


def __place_at_pace(words: list[TranscribedData], start: float, end: Optional[float],
                    pace: float) -> list[TranscribedData]:
    """Spread the words of a line from its start on, each one as long as its letters take at the given pace"""
    letters = sum(__letters(word) for word in words)
    if end is not None and end > start:
        pace = min(pace, (end - start) / letters)

    placed = []
    for word in words:
        duration = __letters(word) * pace
        placed.append(TranscribedData(confidence=0, word=word.word, start=start, end=start + duration))
        start += duration
    return placed


def __confidence(words: list[TranscribedData]) -> float:
    """How well the words fit the audio they were aligned to"""
    return statistics.mean(word.confidence or 0 for word in words)
