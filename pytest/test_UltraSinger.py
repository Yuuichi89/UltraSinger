"""Tests for UltraSinger.py"""

import unittest

from src.UltraSinger import add_hyphen_to_data, remove_unecessary_punctuations
from src.modules.Speech_Recognition.TranscribedData import TranscribedData


class AddHyphenToDataTest(unittest.TestCase):
    def test_syllables_start_with_their_first_letter(self):
        # Arrange
        word = TranscribedData(word="Hello! ", start=1.0, end=2.0, char_starts=[1.0, 1.1, 1.4, 1.6, 1.8],
                               is_phrase_end=True)

        # Act
        result = add_hyphen_to_data([word], [["Hel", "lo! "]])

        # Assert
        self.assertEqual([(d.word, d.start, d.end) for d in result], [("Hel", 1.0, 1.6), ("lo! ", 1.6, 2.0)])
        self.assertEqual([d.is_word_end for d in result], [False, True])
        self.assertEqual([d.is_phrase_end for d in result], [False, True])
        self.assertTrue(all(d.is_hyphen for d in result))

    def test_syllables_share_the_word_equally_without_letter_timing(self):
        # Arrange
        word = TranscribedData(word="Hello! ", start=1.0, end=2.0)

        # Act
        result = add_hyphen_to_data([word], [["Hel", "lo! "]])

        # Assert
        self.assertEqual([(d.word, d.start, d.end) for d in result], [("Hel", 1.0, 1.5), ("lo! ", 1.5, 2.0)])

    def test_words_without_syllables_are_kept(self):
        # Arrange
        word = TranscribedData(word="Hi ", start=1.0, end=2.0)

        # Act
        result = add_hyphen_to_data([word], [None])

        # Assert
        self.assertEqual(result, [word])


class RemoveUnecessaryPunctuationsTest(unittest.TestCase):
    def test_punctuation_marks_the_end_of_a_phrase(self):
        # Arrange
        transcribed_data = [TranscribedData(word="Hello, "), TranscribedData(word="world "),
                            TranscribedData(word="bye! "), TranscribedData(word="line¶ "),
                            TranscribedData(word="Dr. ")]

        # Act
        remove_unecessary_punctuations(transcribed_data)

        # Assert
        self.assertEqual([d.word for d in transcribed_data], ["Hello ", "world ", "bye! ", "line ", "Dr "])
        self.assertEqual([d.is_phrase_end for d in transcribed_data], [True, False, True, True, False])
        self.assertEqual([d.is_line_end for d in transcribed_data], [False, False, False, True, False])


if __name__ == "__main__":
    unittest.main()
