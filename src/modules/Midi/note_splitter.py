"""Turns the syllables of the transcription into notes by following the pitch curve"""

import copy

import librosa
import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter

from modules.Audio.key_detector import quantize_note_to_key
from modules.Midi.MidiSegment import MidiSegment
from modules.Pitcher.pitched_data import PitchedData
from modules.Speech_Recognition.TranscribedData import TranscribedData
from modules.console_colors import ULTRASINGER_HEAD

# Pitch frames below this confidence are breath, consonants or silence and carry no usable pitch
VOICED_CONFIDENCE = 0.6
# A syllable needs at least this many voiced frames to get a pitch of its own
MIN_VOICED_FRAMES = 3
# The pitch of frames with at least this confidence is taken at its word
RELIABLE_CONFIDENCE = 0.9
# Below this confidence there is no voice at all, not even a spoken or whispered one
# (only used for pitch data without loudness)
SOUND_CONFIDENCE = 0.4
# What is this much quieter (dB) than the singing within LEVEL_WINDOW seconds around it is not
# the singer: reverb, background vocals or instruments that are left in the separated vocals
MAX_LEVEL_DROP = 18.0
LEVEL_WINDOW = 5.0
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
# A passage that was transcribed but is not part of the known lyrics is only kept if it is sung
# on a pitch for at least this share of its time. Lyrics may leave out a repeated chorus, but
# what else is missing in them is spoken or not the singer.
MIN_SUNG_SHARE = 0.5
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
# A syllable is over when the voice gets this much quieter (dB) than the syllable was. What
# sounds on at its pitch then is an echo or an instrument that is left in the separated vocals.
MAX_LOUDNESS_DROP = 10.0
# A syllable does not jump by more than this (semitones) from one moment to the next. A voice
# that does is another one (e.g. background vocals that set in when the singer has finished).
MAX_HELD_INTERVAL = 7.0
# Within the time that the alignment gives a syllable, it may pause this long (seconds)
MAX_INNER_GAP = 0.6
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

# In a rap song a line is rapped, not sung, if it has at least this many syllables per second
# or at most this share of notes that are held for HELD_NOTE_LENGTH seconds or longer
MIN_RAP_SPEED = 4.0
MAX_RAP_HELD_SHARE = 0.2
HELD_NOTE_LENGTH = 0.3

CONTINUATION = "~"
FALLBACK_NOTE = 60  # C4, only used when a song has no pitched syllable at all


def create_notes_from_syllables(
        transcribed_data: list[TranscribedData],
        pitched_data: PitchedData,
        allowed_notes: set[str] = None,
        rap_notes: bool = False,
        lyrics_only: bool = False,
) -> tuple[list[MidiSegment], list[TranscribedData]]:
    """Create the notes of a song from its syllables and its pitch curve.

    Every syllable becomes one note. Where the singer really changes the pitch within a
    syllable, it is continued with "~" notes. Words in silent parts (the transcription
    sometimes invents words there) are dropped.

    rap_notes: Make notes whose pitch can not be measured (spoken syllables) rap notes.
               Otherwise they get the pitch of the note before them.
    lyrics_only: Leave out everything the known lyrics do not contain, even if it is sung

    Returns the notes and the transcribed data, one entry per note in both lists.
    """
    print(f"{ULTRASINGER_HEAD} Creating notes from the pitch of each syllable")

    times, midi = __voiced_pitch(pitched_data)
    hop = float(np.median(np.diff(times))) if len(times) > 1 else 0.0
    sound = __sound(pitched_data, hop)
    midi[~sound] = np.nan

    syllables = [copy.copy(data) for data in transcribed_data]
    __remove_overlaps(syllables)
    syllables = __remove_spoken_passages(syllables, times, midi, hop, lyrics_only)
    syllables = __repair_crammed_syllables(syllables, times, midi, hop)
    __move_boundaries_to_pauses(syllables, times, midi, hop)
    __limit_to_singing(syllables, times, midi, hop, pitched_data.loudness)
    syllables = __remove_silent_words(syllables, times, sound)

    notes_per_syllable = []
    for syllable in syllables:
        notes = split_into_notes(times, midi, syllable.start, syllable.end, hop)
        if not notes:
            # No pitch of its own (e.g. only consonants): the pitch is taken from a neighbour below
            notes = [(*__unpitched_span(syllable), None)]
        notes_per_syllable.append(notes)
    __extend_squeezed_syllables(notes_per_syllable)
    __take_reliable_pitch(notes_per_syllable, times, midi, np.asarray(pitched_data.confidence, dtype=float))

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
            midi_segments.append(MidiSegment(note, start, end, word, data.is_phrase_end, data.is_line_end,
                                             is_rap=rap_notes and note is None))

    unpitched = sum(midi_segment.note is None for midi_segment in midi_segments)
    print(f"{ULTRASINGER_HEAD} {unpitched} of {len(midi_segments)} notes have no pitch that could be measured (spoken or rapped)")
    __fill_missing_notes(midi_segments)
    for midi_segment in midi_segments:
        midi_segment.note = librosa.midi_to_note(midi_segment.note, unicode=False)
        if allowed_notes is not None:
            midi_segment.note = quantize_note_to_key(midi_segment.note, allowed_notes)

    return __merge_repeated_continuations(midi_segments, new_transcribed_data)


def mark_rap_lines(midi_segments: list[MidiSegment], line_breaks: set[int]) -> None:
    """Make the notes of the rapped lines of a rap song rap notes, which only count the rhythm.

    Nobody can hit the pitch of fast speech syllable by syllable. Slower lines with held
    notes (a sung hook) keep their pitch. Whether a line is rapped can only be told apart
    from fast singing within a song that is known to be a rap song.

    line_breaks: The indices of the last note of every line, except the last line
    """
    first = 0
    for last in [*sorted(line_breaks), len(midi_segments) - 1]:
        line = midi_segments[first:last + 1]
        first = last + 1
        if not line:
            continue
        syllables = sum(midi_segment.word.strip() != CONTINUATION for midi_segment in line)
        speed = syllables / max(line[-1].end - line[0].start, 0.1)
        held = sum(midi_segment.end - midi_segment.start >= HELD_NOTE_LENGTH for midi_segment in line) / len(line)
        if speed >= MIN_RAP_SPEED or held <= MAX_RAP_HELD_SHARE:
            for midi_segment in line:
                midi_segment.is_rap = True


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


def __limit_to_singing(syllables: list[TranscribedData], times: np.ndarray, midi: np.ndarray,
                       hop: float, loudness: list[float] = None) -> None:
    """Let every syllable last as long as it is sung.

    The alignment only tells when the letters of a syllable are recognized, which says
    little about how long the syllable is held: short words like "I" or "a" often get
    just a few milliseconds, the last word of a phrase sometimes many seconds. So a
    syllable lasts until the singing pauses, gets much quieter than the syllable was or
    jumps to another pitch, at the latest until the next syllable starts.
    """
    loudness = None if loudness is None else np.asarray(loudness, dtype=float)

    for i, syllable in enumerate(syllables):
        limit = min(syllables[i + 1].start if i + 1 < len(syllables) else float("inf"),
                    syllable.end + MAX_HELD_LENGTH)
        last_sung = None
        pitch = None
        loudest = -np.inf
        ends_early = False
        for frame in range(int(np.searchsorted(times, syllable.start, side="left")),
                           int(np.searchsorted(times, limit, side="left"))):
            # Within the time of the alignment the syllable may pause (e.g. for a consonant)
            max_gap = MAX_INNER_GAP if times[frame] < syllable.end else MAX_BRIDGED_GAP
            if last_sung is not None and times[frame] - last_sung > max_gap:
                ends_early = times[frame] < syllable.end
                break
            if np.isnan(midi[frame]):
                continue
            # Within the time of the alignment the loudness goes up and down with the sounds of
            # the syllable. Only what follows has to keep up with it to be a part of the syllable.
            is_held = times[frame] >= syllable.end
            if is_held and loudness is not None and loudness[frame] < loudest - MAX_LOUDNESS_DROP:
                continue
            if pitch is not None and abs(midi[frame] - pitch) > MAX_HELD_INTERVAL:
                continue
            last_sung = times[frame]
            pitch = midi[frame]
            if loudness is not None:
                loudest = max(loudest, loudness[frame])

        if last_sung is not None:
            sung_end = max(min(float(last_sung + hop), limit), syllable.start)
            # Short breaks of the voice within the time of the alignment are part of the syllable
            # (many spoken syllables are voiced for a moment only)
            syllable.end = sung_end if ends_early else max(sung_end, min(syllable.end, limit))


def __sound(pitched_data: PitchedData, hop: float) -> np.ndarray:
    """Tell for every frame of the pitch data whether the singer can be heard in it"""
    confidence = np.asarray(pitched_data.confidence, dtype=float)
    voiced = confidence >= VOICED_CONFIDENCE
    if pitched_data.loudness is None or hop <= 0 or not voiced.any():
        # No loudness known: a voice at least, be it spoken or whispered
        return confidence >= SOUND_CONFIDENCE

    # Loud enough compared to the singing around: the loudest voiced frames nearby,
    # smoothed so that a single pop does not count as singing
    loudness = np.asarray(pitched_data.loudness, dtype=float)
    sung = np.where(voiced, median_filter(loudness, size=5, mode="nearest"), -np.inf)
    level = maximum_filter1d(sung, size=2 * int(LEVEL_WINDOW / hop) + 1, mode="nearest")
    # (no voiced frame nearby at all: nobody sings there)
    return np.isfinite(level) & (loudness >= level - MAX_LEVEL_DROP)


def __remove_silent_words(syllables: list[TranscribedData], times: np.ndarray,
                          sound: np.ndarray) -> list[TranscribedData]:
    """Drop words where the singer can not be heard.

    Spoken or rapped words often have no clear pitch, they are kept. Only words in
    silent parts go, which the transcription sometimes invents, and words that the
    alignment placed on background vocals or instruments.
    """
    def has_sound(syllable: TranscribedData) -> bool:
        # Fast syllables are shorter than the frames it takes to tell, so look a bit around them
        middle = (syllable.start + syllable.end) / 2
        first = int(np.searchsorted(times, min(syllable.start, middle - SOUND_WINDOW / 2), side="left"))
        last = int(np.searchsorted(times, max(syllable.end, middle + SOUND_WINDOW / 2), side="left"))
        return int(sound[first:last].sum()) >= MIN_VOICED_FRAMES

    # The words with their syllables, line by line of the lyrics
    lines = [[[]]]
    for syllable in syllables:
        lines[-1][-1].append(syllable)
        if syllable.is_word_end:
            lines[-1].append([])
            if syllable.is_line_end:
                lines.append([[]])

    remaining = []
    for line in lines:
        words = [word for word in line if word]
        heard = [word for word in words if any(has_sound(syllable) for syllable in word)]
        # A line that is mostly not to be heard is not sung here: what is left of it is a coincidence
        if 2 * len(heard) >= len(words) or not any(word[-1].is_line_end for word in words):
            remaining.extend(syllable for word in heard for syllable in word)
    return remaining


def __remove_spoken_passages(syllables: list[TranscribedData], times: np.ndarray, midi: np.ndarray,
                             hop: float, lyrics_only: bool) -> list[TranscribedData]:
    """Drop passages that the known lyrics do not contain, unless they are sung.

    Sung means on a pitch for most of the time. A spoken introduction can pass as that, and
    neither speed nor held notes tell it apart from fast singing reliably. So lyrics_only
    drops all of these passages, for songs where the lyrics are known to be complete.
    """
    remaining = []
    passage = []
    for syllable in [*syllables, None]:
        if syllable is not None and syllable.is_unconfirmed:
            passage.append(syllable)
            continue
        if passage:
            duration = passage[-1].end - passage[0].start
            sung = len(__voiced_times(times, midi, passage[0].start, passage[-1].end)) * hop
            is_sung = duration > 0 and sung / duration >= MIN_SUNG_SHARE
            words = sum(syllable.is_word_end for syllable in passage)
            print(f"{ULTRASINGER_HEAD} A passage of {words} words at {passage[0].start:.0f} s is not part of the lyrics: "
                  + ("leaving it out" if lyrics_only else
                     "it is sung, keeping it" if is_sung else "it is spoken, leaving it out"))
            if is_sung and not lyrics_only:
                remaining.extend(passage)
            passage = []
        if syllable is not None:
            remaining.append(syllable)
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


def __take_reliable_pitch(notes_per_syllable: list[list[tuple]], times: np.ndarray, midi: np.ndarray,
                          confidence: np.ndarray) -> None:
    """Give every note the pitch that is measured most reliably in its own time.

    Where the notes begin and end was decided on all voiced frames, with a preference
    for staying on a note. The pitch of a note is better taken from the frames the pitch
    detection is sure about: their median, which a slide into the note does not move.
    """
    reliable = np.where(confidence >= RELIABLE_CONFIDENCE, midi, np.nan)
    for notes in notes_per_syllable:
        for i, (start, end, note) in enumerate(notes):
            first = int(np.searchsorted(times, start, side="left"))
            last = int(np.searchsorted(times, end, side="left"))
            pitches = reliable[first:last][~np.isnan(reliable[first:last])]
            if len(pitches) >= MIN_VOICED_FRAMES:
                notes[i] = (start, end, int(np.round(np.median(pitches))))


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
