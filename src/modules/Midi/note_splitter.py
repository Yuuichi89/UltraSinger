"""Turns the syllables of the transcription into notes by following the pitch curve"""

import copy

import librosa
import numpy as np

from modules.Audio.key_detector import quantize_note_to_key
from modules.Midi.MidiSegment import MidiSegment
from modules.Pitcher.pitched_data import PitchedData
from modules.Speech_Recognition.TranscribedData import TranscribedData
from modules.console_colors import ULTRASINGER_HEAD

# Pitch frames below this confidence are breath, consonants or silence and carry no usable pitch
VOICED_CONFIDENCE = 0.6
# A syllable needs at least this many voiced frames to get a pitch of its own
MIN_VOICED_FRAMES = 3
# Below this confidence there is no voice at all, not even a spoken or whispered one
SOUND_CONFIDENCE = 0.4
# A word is checked for a voice in a time span of at least this length (seconds)
SOUND_WINDOW = 0.3
# Pitch changes shorter than this (seconds) are ornaments or glides, not notes
MIN_NOTE_LENGTH = 0.2
# Singing shorter than this (seconds) that stands alone between two pauses is noise
MIN_RUN_LENGTH = 0.1
# Singers often reach a note from slightly below or above. Such a lead-in is shorter than
# this (seconds), at most MAX_SCOOP_INTERVAL semitones away and much shorter than its note.
MAX_SCOOP_LENGTH = 0.3
MAX_SCOOP_INTERVAL = 2
# Syllables shorter than this (seconds) were most likely squeezed in by the alignment
MIN_SYLLABLE_LENGTH = 0.12
# Nobody sings this many syllables in a row within MAX_CRAMMED_DURATION seconds: the alignment
# could not find the passage and crammed it in somewhere
MIN_CRAMMED_SYLLABLES = 6
MAX_CRAMMED_DURATION = 0.5
# Crammed syllables are only spread if that gives each of them at least this much time (seconds)
MIN_SPREAD_SPACING = 0.1
# This many crammed syllables without room to spread them are not sung in this recording at all
MIN_REMOVED_SYLLABLES = 12
# Unvoiced stretches up to this length (seconds) do not interrupt a note
MAX_BRIDGED_GAP = 0.2
# A syllable is held at most this long (seconds) after the alignment has seen its last letter.
# Singing that goes on longer belongs to words that are missing in the lyrics.
MAX_HELD_LENGTH = 4.0
# A note starts at most this long (seconds) before its first voiced frame (leading consonants)
ONSET_LEAD = 0.1
# Two syllables closer than this (seconds) follow each other without a break
MAX_SYLLABLE_DISTANCE = 0.1
# Length (seconds) of a syllable that has no pitch of its own
UNPITCHED_LENGTH = 0.25
# Cost of starting a new note while tracking the pitch. A frame that is n semitones off
# the current note costs n, so a detour of one semitone has to last 2 * penalty frames
# (about 0.13 s) before it is worth a note of its own; vibrato never gets there.
NOTE_CHANGE_PENALTY = 4.0
# Upper limit for the cost of a single frame, so pitch detection glitches stay cheap
MAX_FRAME_COST = 2.5

CONTINUATION = "~"
FALLBACK_NOTE = 60  # C4, only used when a song has no pitched syllable at all


def create_notes_from_syllables(
        transcribed_data: list[TranscribedData],
        pitched_data: PitchedData,
        allowed_notes: set[str] = None,
) -> tuple[list[MidiSegment], list[TranscribedData]]:
    """Create the notes of a song from its syllables and its pitch curve.

    Every syllable becomes one note. Where the singer really changes the pitch within a
    syllable, it is continued with "~" notes. Words in silent parts (the transcription
    sometimes invents words there) are dropped.

    Returns the notes and the transcribed data, one entry per note in both lists.
    """
    print(f"{ULTRASINGER_HEAD} Creating notes from the pitch of each syllable")

    times, midi = __voiced_pitch(pitched_data)
    hop = float(np.median(np.diff(times))) if len(times) > 1 else 0.0

    syllables = [copy.copy(data) for data in transcribed_data]
    __remove_overlaps(syllables)
    syllables = __repair_crammed_syllables(syllables, times, midi, hop)
    __extend_to_end_of_singing(syllables, times, midi, hop)
    syllables = __remove_silent_words(syllables, pitched_data)
    __move_boundaries_to_pauses(syllables, times, midi, hop)

    notes_per_syllable = []
    for syllable in syllables:
        notes = split_into_notes(times, midi, syllable.start, syllable.end, hop)
        if not notes:
            # No pitch of its own (e.g. only consonants): the pitch is taken from a neighbour below
            notes = [(*__unpitched_span(syllable), None)]
        notes_per_syllable.append(notes)
    __extend_squeezed_syllables(notes_per_syllable)

    midi_segments = []
    new_transcribed_data = []
    for syllable, notes in zip(syllables, notes_per_syllable):
        text = str(syllable.word)
        has_space = text.endswith(" ")
        for i, (start, end, note) in enumerate(notes):
            is_last = i == len(notes) - 1
            word = text.rstrip(" ") if i == 0 else CONTINUATION
            if is_last and has_space:
                word += " "

            data = copy.copy(syllable)
            data.word = word
            data.start = start
            data.end = end
            data.is_word_end = syllable.is_word_end and is_last
            data.is_phrase_end = syllable.is_phrase_end and is_last
            data.is_line_end = syllable.is_line_end and is_last
            data.is_hyphen = syllable.is_hyphen or len(notes) > 1
            new_transcribed_data.append(data)
            midi_segments.append(MidiSegment(note, start, end, word, data.is_phrase_end, data.is_line_end))

    __fill_missing_notes(midi_segments)
    for midi_segment in midi_segments:
        midi_segment.note = librosa.midi_to_note(midi_segment.note, unicode=False)
        if allowed_notes is not None:
            midi_segment.note = quantize_note_to_key(midi_segment.note, allowed_notes)

    return __merge_repeated_continuations(midi_segments, new_transcribed_data)


def split_into_notes(times: np.ndarray, midi: np.ndarray, start: float, end: float,
                     hop: float) -> list[tuple[float, float, int]]:
    """Split the time span of a syllable into notes (start, end, midi note).

    times/midi is the pitch curve, with NaN for frames without a usable pitch.
    Returns an empty list if nothing in the span is sung on a pitch.
    """
    first = int(np.searchsorted(times, start, side="left"))
    last = int(np.searchsorted(times, end, side="left"))
    frames = np.arange(first, last)
    frames = frames[~np.isnan(midi[first:last])]
    if len(frames) < MIN_VOICED_FRAMES:
        return []

    # Voiced runs, separated by pauses that are too long to belong to a held note
    pauses = np.flatnonzero(np.diff(times[frames]) > MAX_BRIDGED_GAP) + 1
    runs = np.split(frames, pauses)
    long_runs = [run for run in runs if times[run[-1]] + hop - times[run[0]] >= MIN_RUN_LENGTH]
    if not long_runs:
        long_runs = [max(runs, key=len)]

    notes = []
    for run in long_runs:
        tracked = track_notes(midi[run])
        changes = np.flatnonzero(np.diff(tracked)) + 1
        bounds = [0, *changes.tolist(), len(run)]
        run_notes = []
        for begin, stop in zip(bounds, bounds[1:]):
            note_end = times[run[stop]] if stop < len(run) else times[run[-1]] + hop
            run_notes.append([float(times[run[begin]]), float(note_end), int(tracked[begin])])
        run_notes = __merge_short_notes(run_notes)
        if not notes:
            run_notes = __merge_scoop(run_notes)
        notes.extend(run_notes)

    # The syllable starts with its first note, also when that begins with unvoiced consonants
    notes[0][0] = min(notes[0][0], max(start, notes[0][0] - ONSET_LEAD))
    notes[-1][1] = max(notes[-1][0], min(notes[-1][1], end))
    return [(note_start, note_end, note) for note_start, note_end, note in notes]


def track_notes(values: np.ndarray) -> np.ndarray:
    """Find the sequence of notes (whole semitones) that follows a pitch curve best.

    Staying on a note is free, every change of the note costs NOTE_CHANGE_PENALTY. So the
    result ignores vibrato, glides and glitches and only changes where the pitch settles
    on another note. Returns one midi note per value.
    """
    notes = np.arange(int(np.floor(values.min())), int(np.ceil(values.max())) + 1)
    costs = np.minimum(np.abs(values[:, None] - notes[None, :]), MAX_FRAME_COST)
    frame_count, note_count = costs.shape
    stay = np.arange(note_count)

    total = costs[0].copy()
    previous = np.zeros((frame_count, note_count), dtype=np.int64)
    for i in range(1, frame_count):
        cheapest = int(np.argmin(total))
        change = total[cheapest] + NOTE_CHANGE_PENALTY
        changes = change < total
        previous[i] = np.where(changes, cheapest, stay)
        total = np.where(changes, change, total) + costs[i]

    path = np.empty(frame_count, dtype=np.int64)
    path[-1] = int(np.argmin(total))
    for i in range(frame_count - 1, 0, -1):
        path[i - 1] = previous[i, path[i]]
    return notes[path]


def __unpitched_span(syllable: TranscribedData) -> tuple[float, float]:
    """Time span for a syllable that is not sung on a pitch.

    The alignment stretches such syllables over the silence around them. Keep a short
    note at the side where the rest of the word is.
    """
    if syllable.end - syllable.start <= UNPITCHED_LENGTH:
        return syllable.start, syllable.end
    if syllable.is_word_end:
        return syllable.start, syllable.start + UNPITCHED_LENGTH
    return syllable.end - UNPITCHED_LENGTH, syllable.end


def __merge_short_notes(notes: list[list]) -> list[list]:
    """Merge notes that are too short into the neighbour with the closest pitch"""
    notes = [list(note) for note in notes]
    while len(notes) > 1:
        lengths = [note[1] - note[0] for note in notes]
        shortest = int(np.argmin(lengths))
        if lengths[shortest] >= MIN_NOTE_LENGTH:
            break

        neighbours = [i for i in (shortest - 1, shortest + 1) if 0 <= i < len(notes)]
        target = min(neighbours, key=lambda i: (abs(notes[i][2] - notes[shortest][2]), -lengths[i]))
        notes[target][0] = min(notes[target][0], notes[shortest][0])
        notes[target][1] = max(notes[target][1], notes[shortest][1])
        del notes[shortest]
    return notes


def __merge_scoop(notes: list[list]) -> list[list]:
    """Merge a short lead-in at the beginning of a syllable into the note it leads to"""
    if len(notes) < 2:
        return notes

    lead_in, target = notes[0], notes[1]
    lead_in_length = lead_in[1] - lead_in[0]
    is_scoop = (lead_in_length < MAX_SCOOP_LENGTH
                and target[1] - target[0] >= 2 * lead_in_length
                and abs(target[2] - lead_in[2]) <= MAX_SCOOP_INTERVAL)
    if not is_scoop:
        return notes
    return [[lead_in[0], target[1], target[2]], *notes[2:]]


def __extend_squeezed_syllables(notes_per_syllable: list[list[tuple]]) -> None:
    """Give a squeezed syllable the last continuation note of the syllable before it.

    The alignment tends to notice a syllable late when the one before it is held for a
    long time: the syllable is squeezed into a few milliseconds at the very end, and the
    note it is really sung on shows up as a pitch change within the previous syllable.
    """
    for previous, current in zip(notes_per_syllable, notes_per_syllable[1:]):
        if len(previous) < 2:
            continue
        is_squeezed = current[-1][1] - current[0][0] < MIN_SYLLABLE_LENGTH
        follows_directly = current[0][0] - previous[-1][1] <= MAX_SYLLABLE_DISTANCE
        if is_squeezed and follows_directly:
            start, _, note = previous.pop()
            current[:] = [(start, current[-1][1], note)]


def __voiced_pitch(pitched_data: PitchedData) -> tuple[np.ndarray, np.ndarray]:
    """The pitch curve in (fractional) midi notes, NaN where nothing is sung"""
    times = np.asarray(pitched_data.times, dtype=float)
    frequencies = np.asarray(pitched_data.frequencies, dtype=float)
    confidence = np.asarray(pitched_data.confidence, dtype=float)

    voiced = (confidence >= VOICED_CONFIDENCE) & (frequencies > 0)
    midi = np.full(len(times), np.nan)
    midi[voiced] = librosa.hz_to_midi(frequencies[voiced])
    return times, midi


def __voiced_times(times: np.ndarray, midi: np.ndarray, start: float, end: float) -> np.ndarray:
    first = int(np.searchsorted(times, start, side="left"))
    last = int(np.searchsorted(times, end, side="left"))
    return times[first:last][~np.isnan(midi[first:last])]


def __repair_crammed_syllables(syllables: list[TranscribedData], times: np.ndarray, midi: np.ndarray,
                               hop: float) -> list[TranscribedData]:
    """Spread syllables that the alignment crammed together over the time they are sung in.

    The alignment can not find some passages in the audio (e.g. a long "la la la"). It
    then gives nearly all of the time to one syllable and squeezes the others in next to
    it. Where exactly each of them is sung is unknown, so they share the singing between
    the syllable before and the syllable after them, each according to its length.

    If there is no room for them there, a long crammed passage is not sung in this
    recording at all (lyrics often list more repetitions than a recording has) and is removed.
    """
    # Mark every syllable that is part of a too fast sequence
    is_crammed = [False] * len(syllables)
    for first in range(len(syllables) - MIN_CRAMMED_SYLLABLES + 1):
        last = first + MIN_CRAMMED_SYLLABLES - 1
        if syllables[last].start - syllables[first].start < MAX_CRAMMED_DURATION:
            is_crammed[first:last + 1] = [True] * MIN_CRAMMED_SYLLABLES

    def spacing(index: int) -> float:
        return syllables[index + 1].start - syllables[index].start

    removed = set()
    first = 0
    while first < len(syllables):
        if not is_crammed[first]:
            first += 1
            continue
        last = first
        while last + 1 < len(syllables) and is_crammed[last + 1]:
            last += 1
        next_sequence = last + 1

        # A syllable at the edge that keeps its distance only happens to be next to the crammed ones
        max_spacing = MAX_CRAMMED_DURATION / (MIN_CRAMMED_SYLLABLES - 1)
        while last > first and spacing(last - 1) >= max_spacing:
            last -= 1
        while first < last and spacing(first) >= max_spacing:
            first += 1

        # Including the syllable before, which usually is the one that got all the time
        crammed = syllables[max(first - 1, 0):last + 1]
        start = crammed[0].start
        end = syllables[last + 1].start if last + 1 < len(syllables) else crammed[-1].end
        sung = __voiced_times(times, midi, start, end)
        if last > first and len(sung) * hop / len(crammed) >= max(MIN_SPREAD_SPACING, 2 * (
                syllables[last].start - syllables[first].start) / (last - first)):
            letters = np.cumsum([max(sum(char.isalnum() for char in syllable.word), 1) for syllable in crammed])
            positions = (letters[:-1] / letters[-1] * len(sung)).astype(int)
            starts = [start, *sung[positions].tolist()]
            for syllable, syllable_start, syllable_end in zip(crammed, starts, [*starts[1:], end]):
                syllable.start = float(syllable_start)
                syllable.end = float(syllable_end)
        else:
            # Only whole words are removed
            while first <= last and first > 0 and not syllables[first - 1].is_word_end:
                first += 1
            while last >= first and not syllables[last].is_word_end:
                last -= 1
            if last - first + 1 >= MIN_REMOVED_SYLLABLES:
                removed.update(range(first, last + 1))
        first = next_sequence

    return [syllable for index, syllable in enumerate(syllables) if index not in removed]


def __extend_to_end_of_singing(syllables: list[TranscribedData], times: np.ndarray, midi: np.ndarray,
                               hop: float) -> None:
    """Let every syllable last as long as it is sung.

    The alignment only tells when the letters of a syllable are recognized, which says
    little about how long the syllable is held (short words like "I" or "a" often get
    just a few milliseconds). So a syllable lasts until the singing pauses, at the
    latest until the next syllable starts.
    """
    for i, syllable in enumerate(syllables):
        limit = min(syllables[i + 1].start if i + 1 < len(syllables) else float("inf"),
                    syllable.end + MAX_HELD_LENGTH)
        voiced = __voiced_times(times, midi, syllable.start, limit)
        sung_before_end = voiced[voiced < syllable.end]
        last_sung = sung_before_end[-1] if len(sung_before_end) else syllable.end
        end = syllable.end
        for time in voiced[voiced >= syllable.end]:
            if time - last_sung > MAX_BRIDGED_GAP:
                break
            last_sung = time
            end = min(float(time + hop), limit)
        syllable.end = end


def __remove_silent_words(syllables: list[TranscribedData], pitched_data: PitchedData) -> list[TranscribedData]:
    """Drop words where there is no voice at all.

    Spoken or rapped words often have no clear pitch, they are kept. Only words in
    silent parts go, which the transcription sometimes invents.
    """
    times = np.asarray(pitched_data.times, dtype=float)
    sound = np.asarray(pitched_data.confidence, dtype=float) >= SOUND_CONFIDENCE

    def has_sound(syllable: TranscribedData) -> bool:
        # Fast syllables are shorter than the frames it takes to tell, so look a bit around them
        middle = (syllable.start + syllable.end) / 2
        first = int(np.searchsorted(times, min(syllable.start, middle - SOUND_WINDOW / 2), side="left"))
        last = int(np.searchsorted(times, max(syllable.end, middle + SOUND_WINDOW / 2), side="left"))
        return int(sound[first:last].sum()) >= MIN_VOICED_FRAMES

    remaining = []
    word = []
    for data in syllables:
        word.append(data)
        if data.is_word_end:
            if any(has_sound(syllable) for syllable in word):
                remaining.extend(word)
            word = []
    remaining.extend(word)
    return remaining


def __remove_overlaps(syllables: list[TranscribedData]) -> None:
    """Make sure that no syllable starts before the previous one has ended"""
    for previous, current in zip(syllables, syllables[1:]):
        current.start = max(current.start, previous.start)
        current.end = max(current.end, current.start)
        previous.end = min(previous.end, current.start)


def __move_boundaries_to_pauses(syllables: list[TranscribedData], times: np.ndarray, midi: np.ndarray,
                                hop: float) -> None:
    """Move the boundary between two syllables into a pause in the singing next to it.

    The alignment places the boundaries only roughly. A pause in the singing is the far
    more likely place for one, so a short bit of singing that is cut off from the rest of
    its syllable by a pause and touches the neighbour syllable is handed over to that one.
    """
    for previous, current in zip(syllables, syllables[1:]):
        if current.start - previous.end > MAX_SYLLABLE_DISTANCE:
            continue

        voiced_previous = __voiced_times(times, midi, previous.start, previous.end)
        voiced_current = __voiced_times(times, midi, current.start, current.end)

        # |  previous  ...  pp|current  |  ->  |  previous  |  ppcurrent  |
        tail = __split_at_last_pause(voiced_previous)
        if tail is not None and __is_fragment(tail, voiced_previous):
            before_pause = voiced_previous[len(voiced_previous) - len(tail) - 1]
            previous.end = float(before_pause + hop)
            current.start = float(tail[0])
            continue

        # |  previous|cc  ...  current  |  ->  |  previouscc  |  current  |
        head = __split_at_first_pause(voiced_current)
        if head is not None and __is_fragment(head, voiced_current):
            previous.end = float(head[-1] + hop)
            current.start = float(voiced_current[len(head)])


def __split_at_last_pause(voiced: np.ndarray) -> np.ndarray | None:
    """The voiced frames after the last pause, None if there is no pause"""
    pauses = np.flatnonzero(np.diff(voiced) > MAX_BRIDGED_GAP)
    if len(pauses) == 0:
        return None
    return voiced[pauses[-1] + 1:]


def __split_at_first_pause(voiced: np.ndarray) -> np.ndarray | None:
    """The voiced frames before the first pause, None if there is no pause"""
    pauses = np.flatnonzero(np.diff(voiced) > MAX_BRIDGED_GAP)
    if len(pauses) == 0:
        return None
    return voiced[:pauses[0] + 1]


def __is_fragment(part: np.ndarray, whole: np.ndarray) -> bool:
    """A fragment is long enough to be heard, but clearly the smaller part of its syllable"""
    return MIN_VOICED_FRAMES <= len(part) < len(whole) / 2


def __fill_missing_notes(midi_segments: list[MidiSegment]) -> None:
    """Give notes without a pitch the pitch of the previous (or else the next) note"""
    known = next((segment.note for segment in midi_segments if segment.note is not None), FALLBACK_NOTE)
    for midi_segment in midi_segments:
        if midi_segment.note is None:
            midi_segment.note = known
        known = midi_segment.note


def __merge_repeated_continuations(
        midi_segments: list[MidiSegment],
        transcribed_data: list[TranscribedData],
) -> tuple[list[MidiSegment], list[TranscribedData]]:
    """Merge "~" notes into the previous note if they repeat its pitch without a pause.

    This happens when two different pitches end up on the same note of the key.
    """
    new_segments = []
    new_data = []
    for midi_segment, data in zip(midi_segments, transcribed_data):
        is_continuation = midi_segment.word.strip() == CONTINUATION
        if (is_continuation and new_segments
                and new_segments[-1].note == midi_segment.note
                and midi_segment.start - new_segments[-1].end <= MAX_BRIDGED_GAP):
            new_segments[-1].end = new_data[-1].end = midi_segment.end
            if midi_segment.word.endswith(" "):
                new_segments[-1].word = new_data[-1].word = new_segments[-1].word.rstrip(" ") + " "
            new_data[-1].is_word_end = data.is_word_end
            new_segments[-1].is_phrase_end = new_data[-1].is_phrase_end = data.is_phrase_end
            new_segments[-1].is_line_end = new_data[-1].is_line_end = data.is_line_end
            continue
        new_segments.append(midi_segment)
        new_data.append(data)
    return new_segments, new_data
