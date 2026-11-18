"""Tests for note_splitter.py"""

import unittest

import librosa
import numpy as np

from src.modules.Midi.note_splitter import create_notes_from_syllables, track_notes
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

    def test_syllable_is_not_held_for_ever(self):
        # After "Oh" the singing goes on for 10 seconds with words that are not in the lyrics
        pitched_data = pitch_curve([(11.0, 60)])
        transcribed_data = [syllable("Oh ", 0.0, 1.0)]

        midi_segments, _ = create_notes_from_syllables(transcribed_data, pitched_data)

        self.assert_notes(midi_segments, [("Oh ", "C4", 0.0, 5.0)])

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
