"""Tests for note_splitter.py"""

import unittest

import librosa
import numpy as np

from src.modules.Midi.MidiSegment import MidiSegment
from src.modules.Midi.note_splitter import create_notes_from_syllables, mark_rap_lines, track_notes
from src.modules.Pitcher.pitched_data import PitchedData
from src.modules.Speech_Recognition.TranscribedData import TranscribedData

HOP = 0.016
TOLERANCE = 2 * HOP


SPOKEN = "spoken"


def pitch_curve(sections: list[tuple[float, float | str | None]]) -> PitchedData:
    """Pitch curve of consecutive sections (duration in seconds and its midi note, None for silence
    or SPOKEN for a voice without a clear pitch)"""
    frequencies = []
    confidence = []
    for duration, note in sections:
        frames = round(duration / HOP)
        if note is None or note == SPOKEN:
            frequencies += [0.0 if note is None else 150.0] * frames
            confidence += [0.0 if note is None else 0.5] * frames
        else:
            frequencies += [float(librosa.midi_to_hz(note))] * frames
            confidence += [1.0] * frames
    times = [i * HOP for i in range(len(frequencies))]
    return PitchedData(times, frequencies, confidence)


def syllable(word: str, start: float, end: float) -> TranscribedData:
    return TranscribedData(word=word, start=start, end=end, is_word_end=word.endswith(" "))


class TrackNotesTest(unittest.TestCase):
    def test_follows_a_change_of_the_note(self):
        values = np.array([60.1] * 30 + [61.9] * 30)

        self.assertEqual(track_notes(values).tolist(), [60] * 30 + [62] * 30)

    def test_ignores_vibrato(self):
        values = 60 + 0.8 * np.sin(np.arange(100) * 0.6)

        self.assertEqual(set(track_notes(values).tolist()), {60})

    def test_ignores_glitches(self):
        values = np.array([60.0] * 30 + [72.0] * 2 + [60.0] * 30)

        self.assertEqual(set(track_notes(values).tolist()), {60})


class MarkRapLinesTest(unittest.TestCase):
    def test_fast_lines_become_rap_notes_and_a_sung_hook_keeps_its_pitch(self):
        # Eight syllables in 1.6 seconds, then a hook of three notes that are held for half a second each
        rapped = [MidiSegment("C4", i * 0.2, (i + 1) * 0.2, "yo ") for i in range(8)]
        hook = [MidiSegment("E4", 2.0 + i * 0.6, 2.5 + i * 0.6, "ooh ") for i in range(3)]

        mark_rap_lines(rapped + hook, {7})

        self.assertEqual([s.is_rap for s in rapped], [True] * 8)
        self.assertEqual([s.is_rap for s in hook], [False] * 3)

    def test_slow_spoken_line_without_held_notes_is_rap_too(self):
        # Three short syllables with breaks between them
        line = [MidiSegment("C4", i * 0.5, i * 0.5 + 0.15, "hey ") for i in range(3)]

        mark_rap_lines(line, set())

        self.assertEqual([s.is_rap for s in line], [True] * 3)


class CreateNotesFromSyllablesTest(unittest.TestCase):
    def assert_notes(self, midi_segments, expected):
        self.assertEqual([(s.word, s.note) for s in midi_segments], [(word, note) for word, note, _, _ in expected])
        for midi_segment, (_, _, start, end) in zip(midi_segments, expected):
            self.assertAlmostEqual(midi_segment.start, start, delta=TOLERANCE)
            self.assertAlmostEqual(midi_segment.end, end, delta=TOLERANCE)

    def test_one_note_per_syllable(self):
        pitched_data = pitch_curve([(1.0, 60), (1.0, 62)])
        transcribed_data = [syllable("Hel", 0.0, 1.0), syllable("lo ", 1.0, 2.0)]

        midi_segments, new_data = create_notes_from_syllables(transcribed_data, pitched_data)

        self.assert_notes(midi_segments, [("Hel", "C4", 0.0, 1.0), ("lo ", "D4", 1.0, 2.0)])
        self.assertEqual([d.word for d in new_data], ["Hel", "lo "])
        self.assertEqual([d.is_word_end for d in new_data], [False, True])

    def test_change_of_the_note_within_a_syllable_is_continued(self):
        pitched_data = pitch_curve([(0.5, 60), (0.5, 64)])
        transcribed_data = [syllable("Oh ", 0.0, 1.0)]

        midi_segments, new_data = create_notes_from_syllables(transcribed_data, pitched_data)

        self.assert_notes(midi_segments, [("Oh", "C4", 0.0, 0.5), ("~ ", "E4", 0.5, 1.0)])
        self.assertEqual([d.is_word_end for d in new_data], [False, True])

    def test_short_lead_in_is_no_note(self):
        pitched_data = pitch_curve([(0.15, 58), (0.85, 60)])
        transcribed_data = [syllable("Oh ", 0.0, 1.0)]

        midi_segments, _ = create_notes_from_syllables(transcribed_data, pitched_data)

        self.assert_notes(midi_segments, [("Oh ", "C4", 0.0, 1.0)])

    def test_note_ends_with_the_singing(self):
        pitched_data = pitch_curve([(1.0, 60), (1.0, None)])
        transcribed_data = [syllable("Oh ", 0.0, 2.0)]

        midi_segments, _ = create_notes_from_syllables(transcribed_data, pitched_data)

        self.assert_notes(midi_segments, [("Oh ", "C4", 0.0, 1.0)])

    def test_syllable_lasts_as_long_as_it_is_sung(self):
        # The alignment gives "I" only 40 ms, but it is held until "know" starts
        pitched_data = pitch_curve([(1.0, 60), (1.0, 62)])
        transcribed_data = [syllable("I ", 0.1, 0.14), syllable("know ", 1.0, 1.5)]

        midi_segments, _ = create_notes_from_syllables(transcribed_data, pitched_data)

        self.assert_notes(midi_segments, [("I ", "C4", 0.1, 1.0), ("know ", "D4", 1.0, 2.0)])

    def test_crammed_syllables_share_the_singing(self):
        # The alignment gave "Oh" three seconds and crammed the eight "la" into 0.4 seconds after it.
        # Sung are 4 seconds, then nothing for 2 seconds until "end".
        pitched_data = pitch_curve([(4.0, 60), (2.0, None), (1.0, 62)])
        transcribed_data = [syllable("Oh ", 0.0, 3.0)]
        transcribed_data += [syllable("la ", 3.0 + i * 0.05, 3.05 + i * 0.05) for i in range(8)]
        transcribed_data += [syllable("end ", 6.0, 7.0)]

        midi_segments, _ = create_notes_from_syllables(transcribed_data, pitched_data)

        # 18 letters share 4 seconds: "Oh" and every "la" last 2/18 of them
        self.assertEqual([s.word for s in midi_segments], ["Oh "] + ["la "] * 8 + ["end "])
        for i, midi_segment in enumerate(midi_segments[:9]):
            self.assertAlmostEqual(midi_segment.start, i * 4 / 9, delta=TOLERANCE)
            self.assertAlmostEqual(midi_segment.end, (i + 1) * 4 / 9, delta=TOLERANCE)
        self.assertAlmostEqual(midi_segments[9].start, 6.0, delta=TOLERANCE)

    def test_fast_syllables_stay_if_there_is_no_room_for_them(self):
        # Eight syllables within 0.4 seconds, directly between two other words
        pitched_data = pitch_curve([(2.0, 60)])
        transcribed_data = [syllable("Oh ", 0.0, 0.2)]
        transcribed_data += [syllable("la ", 0.2 + i * 0.05, 0.25 + i * 0.05) for i in range(8)]
        transcribed_data += [syllable("end ", 0.7, 2.0)]

        midi_segments, _ = create_notes_from_syllables(transcribed_data, pitched_data)

        self.assertAlmostEqual(midi_segments[1].start, 0.2, delta=TOLERANCE)
        self.assertAlmostEqual(midi_segments[8].start, 0.55, delta=TOLERANCE)

    def test_long_crammed_passage_without_room_is_removed(self):
        # Twenty "la" within one second, directly between two other words
        pitched_data = pitch_curve([(3.0, 60)])
        transcribed_data = [syllable("Oh ", 0.0, 0.2)]
        transcribed_data += [syllable("la ", 0.2 + i * 0.05, 0.25 + i * 0.05) for i in range(20)]
        transcribed_data += [syllable("end ", 1.4, 3.0)]

        midi_segments, new_data = create_notes_from_syllables(transcribed_data, pitched_data)

        self.assertEqual([s.word for s in midi_segments], ["Oh ", "end "])
        self.assertEqual([d.word for d in new_data], ["Oh ", "end "])

    def test_spoken_word_is_kept(self):
        pitched_data = pitch_curve([(1.0, 60), (0.2, None), (0.6, SPOKEN)])
        transcribed_data = [syllable("Hi ", 0.0, 1.0), syllable("yo ", 1.2, 1.4)]

        midi_segments, _ = create_notes_from_syllables(transcribed_data, pitched_data)

        self.assert_notes(midi_segments, [("Hi ", "C4", 0.0, 1.0), ("yo ", "C4", 1.2, 1.4)])

    def test_syllable_ends_when_only_a_quiet_echo_is_left(self):
        # "one" is sung for half a second, then its pitch sounds on 15 dB quieter until "two" starts
        pitched_data = pitch_curve([(2.0, 60), (1.0, 62)])
        frames = len(pitched_data.times)
        pitched_data.loudness = [-5.0 if time < 0.5 or time >= 2.0 else -20.0 for time in pitched_data.times]
        self.assertEqual(len(pitched_data.loudness), frames)
        transcribed_data = [syllable("one ", 0.0, 0.3), syllable("two ", 2.0, 2.5)]

        midi_segments, _ = create_notes_from_syllables(transcribed_data, pitched_data)

        self.assert_notes(midi_segments, [("one ", "C4", 0.0, 0.5), ("two ", "D4", 2.0, 3.0)])

    def test_syllable_ends_when_another_voice_sets_in(self):
        # The singer holds "Oh" for a second, then a choir sets in an octave higher
        pitched_data = pitch_curve([(1.0, 60), (2.0, 72)])
        pitched_data.loudness = [-5.0] * len(pitched_data.times)
        transcribed_data = [syllable("Oh ", 0.0, 0.3)]

        midi_segments, _ = create_notes_from_syllables(transcribed_data, pitched_data)

        self.assert_notes(midi_segments, [("Oh ", "C4", 0.0, 1.0)])

    def test_line_that_is_mostly_not_to_be_heard_is_removed(self):
        # Of the first line of the lyrics only its last word happens to be where something is sung
        pitched_data = pitch_curve([(2.0, None), (2.0, 60)])
        transcribed_data = [syllable("one ", 0.5, 0.9), syllable("two ", 1.0, 1.4), syllable("three ", 2.0, 2.2),
                            syllable("four ", 2.2, 3.0), syllable("five ", 3.0, 4.0)]
        transcribed_data[2].is_line_end = True
        transcribed_data[4].is_line_end = True

        midi_segments, _ = create_notes_from_syllables(transcribed_data, pitched_data)

        self.assertEqual([s.word for s in midi_segments], ["four ", "five "])

    def test_syllable_ends_with_the_singing_even_if_the_alignment_says_otherwise(self):
        # The alignment gives "Oh" eight seconds, but it is sung for one. Then somebody speaks.
        pitched_data = pitch_curve([(1.0, 60), (2.0, None), (5.0, 50)])
        transcribed_data = [syllable("Oh ", 0.0, 8.0)]

        midi_segments, _ = create_notes_from_syllables(transcribed_data, pitched_data)

        self.assert_notes(midi_segments, [("Oh ", "C4", 0.0, 1.0)])

    def test_syllable_is_not_held_for_ever(self):
        # After "Oh" the singing goes on for 10 seconds with words that are not in the lyrics
        pitched_data = pitch_curve([(11.0, 60)])
        transcribed_data = [syllable("Oh ", 0.0, 1.0)]

        midi_segments, _ = create_notes_from_syllables(transcribed_data, pitched_data)

        self.assert_notes(midi_segments, [("Oh ", "C4", 0.0, 5.0)])

    def test_loud_word_without_pitch_is_kept(self):
        # "Hey" is shouted: loud, but the pitch detection is not confident at all
        pitched_data = pitch_curve([(0.5, None), (1.0, 60)])
        pitched_data.loudness = [-5.0] * len(pitched_data.times)
        transcribed_data = [syllable("Hey ", 0.0, 0.4), syllable("you ", 0.5, 1.5)]

        midi_segments, _ = create_notes_from_syllables(transcribed_data, pitched_data)

        self.assertEqual([s.word for s in midi_segments], ["Hey ", "you "])

    def test_quiet_word_is_dropped(self):
        # 25 dB below the singing next to it is a flute or a background singer, whatever its pitch
        pitched_data = pitch_curve([(1.0, 60), (1.0, 62)])
        pitched_data.loudness = [-5.0 if time < 1.0 else -30.0 for time in pitched_data.times]
        transcribed_data = [syllable("Hi ", 0.0, 0.9), syllable("ghost ", 1.3, 1.9)]

        midi_segments, _ = create_notes_from_syllables(transcribed_data, pitched_data)

        self.assertEqual([s.word for s in midi_segments], ["Hi "])

    def test_quiet_passage_far_from_loud_singing_is_kept(self):
        # A quiet verse, the loud chorus comes 10 seconds later
        pitched_data = pitch_curve([(1.0, 60), (10.0, None), (1.0, 62)])
        pitched_data.loudness = [-30.0 if time < 1.0 else -5.0 for time in pitched_data.times]
        transcribed_data = [syllable("soft ", 0.0, 1.0), syllable("loud ", 11.0, 12.0)]

        midi_segments, _ = create_notes_from_syllables(transcribed_data, pitched_data)

        self.assert_notes(midi_segments, [("soft ", "C4", 0.0, 1.0), ("loud ", "D4", 11.0, 12.0)])

    def test_passage_that_the_lyrics_do_not_contain_is_only_kept_if_it_is_sung(self):
        # Neither the spoken line nor the repeated chorus is part of the lyrics
        pitched_data = pitch_curve([(1.0, 60), (1.0, SPOKEN), (1.0, 62), (1.0, 64)])
        transcribed_data = [syllable("lyrics ", 0.0, 1.0), syllable("dialogue ", 1.0, 2.0),
                            syllable("more ", 2.0, 3.0), syllable("chorus ", 3.0, 4.0)]
        transcribed_data[1].is_unconfirmed = True
        transcribed_data[3].is_unconfirmed = True

        midi_segments, _ = create_notes_from_syllables(transcribed_data, pitched_data)

        self.assertEqual([s.word for s in midi_segments], ["lyrics ", "more ", "chorus "])

    def test_passage_missing_in_the_lyrics_is_left_out_on_request(self):
        # A spoken introduction on a steady pitch passes as sung
        pitched_data = pitch_curve([(2.0, 55), (2.0, 60)])
        transcribed_data = [syllable("bla ", i * 0.2, (i + 1) * 0.2) for i in range(10)]
        for data in transcribed_data:
            data.is_unconfirmed = True
        transcribed_data.append(syllable("song ", 2.0, 4.0))

        midi_segments, _ = create_notes_from_syllables(transcribed_data, pitched_data)
        self.assertEqual(len(midi_segments), 11)

        midi_segments, _ = create_notes_from_syllables(transcribed_data, pitched_data, lyrics_only=True)
        self.assertEqual([s.word for s in midi_segments], ["song "])

    def test_word_in_silence_is_dropped(self):
        pitched_data = pitch_curve([(1.0, 60), (1.0, None)])
        transcribed_data = [syllable("Hi ", 0.0, 1.0), syllable("ghost ", 1.2, 1.8)]

        midi_segments, new_data = create_notes_from_syllables(transcribed_data, pitched_data)

        self.assert_notes(midi_segments, [("Hi ", "C4", 0.0, 1.0)])
        self.assertEqual(len(new_data), 1)

    def test_syllable_without_pitch_gets_the_pitch_of_its_neighbour(self):
        pitched_data = pitch_curve([(0.3, None), (1.0, 60)])
        transcribed_data = [syllable("Pst", 0.0, 0.25), syllable("ja ", 0.3, 1.3)]

        midi_segments, _ = create_notes_from_syllables(transcribed_data, pitched_data)

        self.assert_notes(midi_segments, [("Pst", "C4", 0.0, 0.25), ("ja ", "C4", 0.3, 1.3)])

    def test_squeezed_syllable_takes_the_continuation_of_the_previous_syllable(self):
        pitched_data = pitch_curve([(1.0, 60), (1.0, 64)])
        transcribed_data = [syllable("im", 0.0, 1.95), syllable("mer ", 1.95, 2.0)]

        midi_segments, _ = create_notes_from_syllables(transcribed_data, pitched_data)

        self.assert_notes(midi_segments, [("im", "C4", 0.0, 1.0), ("mer ", "E4", 1.0, 2.0)])

    def test_boundary_of_syllables_moves_to_the_pause(self):
        # "two" is sung from 1.4 on, but the alignment lets it begin at 1.7
        pitched_data = pitch_curve([(1.0, 60), (0.4, None), (1.3, 62)])
        transcribed_data = [syllable("one ", 0.0, 1.7), syllable("two ", 1.7, 2.7)]

        midi_segments, _ = create_notes_from_syllables(transcribed_data, pitched_data)

        self.assert_notes(midi_segments, [("one ", "C4", 0.0, 1.0), ("two ", "D4", 1.4, 2.7)])

    def test_note_takes_the_pitch_of_its_reliable_frames(self):
        # Most of the note is sung a bit flat and breathy (the pitch detection is not sure about it),
        # its clear end is closer to C sharp than to C
        pitched_data = pitch_curve([(0.5, 60.4), (0.3, 60.6)])
        pitched_data.confidence = [0.7 if time < 0.5 else 1.0 for time in pitched_data.times]
        transcribed_data = [syllable("Oh ", 0.0, 0.8)]

        midi_segments, _ = create_notes_from_syllables(transcribed_data, pitched_data)

        self.assert_notes(midi_segments, [("Oh ", "C#4", 0.0, 0.8)])

    def test_syllable_without_pitch_becomes_a_rap_note_on_request(self):
        pitched_data = pitch_curve([(0.5, SPOKEN), (1.0, 60)])
        transcribed_data = [syllable("Yo ", 0.0, 0.4), syllable("sing ", 0.5, 1.5)]

        midi_segments, _ = create_notes_from_syllables(transcribed_data, pitched_data, rap_notes=True)
        self.assertEqual([(s.word, s.is_rap) for s in midi_segments], [("Yo ", True), ("sing ", False)])

        midi_segments, _ = create_notes_from_syllables(transcribed_data, pitched_data)
        self.assertEqual([s.is_rap for s in midi_segments], [False, False])

    def test_notes_are_quantized_to_the_key(self):
        # C sharp is not part of the key, so both halves of the syllable end up on the same note
        pitched_data = pitch_curve([(0.5, 60), (0.5, 61)])
        transcribed_data = [syllable("Oh ", 0.0, 1.0)]

        midi_segments, new_data = create_notes_from_syllables(transcribed_data, pitched_data, {"C"})

        self.assert_notes(midi_segments, [("Oh ", "C4", 0.0, 1.0)])
        self.assertEqual([d.word for d in new_data], ["Oh "])
        self.assertTrue(new_data[0].is_word_end)


if __name__ == "__main__":
    unittest.main()
