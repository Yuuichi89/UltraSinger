"""Tests for lyrics_correction.py"""

import unittest

from src.modules.Lyrics.lyrics_correction import (
    correct_transcription,
    parse_lyrics,
    realign_to_synced_lyrics,
)
from src.modules.Speech_Recognition.TranscribedData import TranscribedData


class ParseLyricsTest(unittest.TestCase):
    def test_tags_and_section_labels_are_removed(self):
        lyrics = parse_lyrics("[Verse 1]\nHello world\n\nChorus x 2\nRefrain:\nPART 2\nagain\n")

        self.assertEqual(lyrics.lines, [["Hello", "world"], ["again"]])
        self.assertIsNone(lyrics.time_spans)

    def test_background_vocals_in_brackets_are_removed(self):
        lyrics = parse_lyrics("[00:01.00] Hello world (oh, oh)\n[00:03.00] (Spoken:\n[00:05.00] over two lines)\n"
                              "[00:07.00] again")

        self.assertEqual(lyrics.lines, [["Hello", "world"], ["again"]])
        self.assertEqual(lyrics.time_spans, [(1.0, 3.0), (7.0, None)])

    def test_synced_lyrics_have_the_time_span_of_every_line(self):
        lyrics = parse_lyrics("[00:12.50] Hello world\n[00:15.00] again\n[01:02.00]\n")

        self.assertEqual(lyrics.lines, [["Hello", "world"], ["again"]])
        self.assertEqual(lyrics.time_spans, [(12.5, 15.0), (15.0, 62.0)])

    def test_cyrillic_lookalikes_in_latin_text_are_replaced(self):
        # "Неllо" and "аgаin" contain Cyrillic letters that look like Latin ones
        lyrics = parse_lyrics("Неllо you аgаin")

        self.assertEqual(lyrics.lines, [["Hello", "you", "again"]])

    def test_cyrillic_text_stays_cyrillic(self):
        lyrics = parse_lyrics("Привет мир")

        self.assertEqual(lyrics.lines, [["Привет", "мир"]])

    def test_lines_are_converted(self):
        lyrics = parse_lyrics("[00:01.00] I am 12", lambda line: line.replace("12", "twelve"))

        self.assertEqual(lyrics.lines, [["I", "am", "twelve"]])


class CorrectTranscriptionTest(unittest.TestCase):
    def test_misheard_and_missing_words_come_from_the_lyrics(self):
        segments = [
            {"text": " Hello word this is", "start": 0.0, "end": 4.0},
            {"text": " a second lime", "start": 5.0, "end": 8.0},
        ]
        lyrics = parse_lyrics("Hello world, this is\nMy second line")

        corrected = correct_transcription(segments, lyrics)

        self.assertEqual([s["text"] for s in corrected.segments], ["Hello world, this is¶", "My second line¶"])
        self.assertAlmostEqual(corrected.coverage, 4 / 7)
        self.assertEqual(corrected.heard_words, 4)
        self.assertEqual([(s["start"], s["end"]) for s in corrected.segments], [(0.0, 4.0), (5.0, 8.0)])
        self.assertEqual(corrected.lines, [0, 0, 0, 0, 1, 1, 1])
        self.assertEqual(corrected.heard, [True, False, True, True, False, True, False])

    def test_last_word_of_every_line_is_marked(self):
        segments = [{"text": "he said go now", "start": 0.0, "end": 4.0}]
        lyrics = parse_lyrics('He said "go!"\nnow')

        corrected = correct_transcription(segments, lyrics)

        self.assertEqual([s["text"] for s in corrected.segments], ['He said "go!"¶ now¶'])

    def test_word_that_was_not_heard_stays_with_its_line(self):
        segments = [
            {"text": "one two three", "start": 0.0, "end": 3.0},
            {"text": "five six seven", "start": 4.0, "end": 7.0},
        ]
        lyrics = parse_lyrics("one two three four\nfive six seven")

        corrected = correct_transcription(segments, lyrics)

        self.assertEqual([s["text"] for s in corrected.segments], ["one two three four¶", "five six seven¶"])

    def test_long_passage_that_the_lyrics_do_not_contain_is_kept(self):
        segments = [
            {"text": "one two three four", "start": 0.0, "end": 3.0},
            {"text": "la la la la la la la", "start": 4.0, "end": 7.0},
            {"text": "five six seven eight", "start": 8.0, "end": 11.0},
        ]
        lyrics = parse_lyrics("one two three four\nfive six seven eight")

        corrected = correct_transcription(segments, lyrics)

        self.assertEqual([s["text"] for s in corrected.segments],
                         ["one two three four¶", "la la la la la la la", "five six seven eight¶"])
        self.assertEqual(corrected.lines, [0] * 4 + [None] * 7 + [1] * 4)

    def test_repeated_chorus_keeps_its_place(self):
        # The second chorus was heard better than the first one, still each one stays where it is
        segments = [
            {"text": "la la hey you", "start": 0.0, "end": 3.0},
            {"text": "this is the verse", "start": 4.0, "end": 7.0},
            {"text": "la la la hey you there", "start": 8.0, "end": 11.0},
        ]
        lyrics = parse_lyrics("la la la hey you there\nthis is the verse\nla la la hey you there")

        corrected = correct_transcription(segments, lyrics)

        self.assertEqual([s["text"] for s in corrected.segments],
                         ["la la la hey you there¶", "this is the verse¶", "la la la hey you there¶"])

    def test_lyrics_of_another_song_are_ignored(self):
        segments = [{"text": "one two three four five six", "start": 0.0, "end": 3.0}]
        lyrics = parse_lyrics("completely different words\none more line")

        self.assertIsNone(correct_transcription(segments, lyrics))


class RealignToSyncedLyricsTest(unittest.TestCase):
    LYRICS = "[00:10.00] one two\n[00:20.00] three four\n[00:30.00] five six\n[00:40.00] seven eight\n[00:50.00]"

    def arrange(self, third_line_start: float, confidence_at_time_stamp: float):
        """Four lines that were found one second after their time stamps, except the third one"""
        lyrics = parse_lyrics(self.LYRICS)
        segments = [{"text": "one two three four five six seven eight", "start": 0.0, "end": 60.0}]
        corrected = correct_transcription(segments, lyrics)
        starts = [11.0, 21.0, third_line_start, 41.0]
        transcribed_data = []
        for line, start in zip(lyrics.lines, starts):
            for i, word in enumerate(line):
                transcribed_data.append(
                    TranscribedData(word=word + " ", start=start + i, end=start + i + 0.5, confidence=0.5))
        aligned_segments = []

        def align(segments_to_align):
            aligned_segments.extend(segments_to_align)
            return [TranscribedData(word=word + " ", start=segment["start"] + 0.8 + i, end=segment["start"] + 1.3 + i,
                                    confidence=confidence_at_time_stamp)
                    for segment in segments_to_align for i, word in enumerate(segment["text"].split())]

        return transcribed_data, corrected, lyrics, align, aligned_segments

    def test_misplaced_line_is_moved_to_its_time_stamp(self):
        transcribed_data, corrected, lyrics, align, aligned_segments = self.arrange(36.0, 0.9)

        result = realign_to_synced_lyrics(transcribed_data, corrected, lyrics, align)

        # The video is one second behind the lyrics, so the line is searched around 31 s
        self.assertEqual(len(aligned_segments), 1)
        self.assertEqual(aligned_segments[0]["text"], "five six")
        self.assertAlmostEqual(aligned_segments[0]["start"], 30.2)
        self.assertAlmostEqual(aligned_segments[0]["end"], 41.4)
        self.assertEqual([round(d.start, 1) for d in result], [11.0, 12.0, 21.0, 22.0, 31.0, 32.0, 41.0, 42.0])
        self.assertEqual([d.word for d in result], [d.word for d in transcribed_data])

    def test_line_near_its_time_stamp_stays_if_it_fits_worse_there(self):
        # Half a second after its time stamp, and the words fit the audio much better there
        transcribed_data, corrected, lyrics, align, _ = self.arrange(31.5, 0.1)

        result = realign_to_synced_lyrics(transcribed_data, corrected, lyrics, align)

        self.assertEqual([d.start for d in result], [d.start for d in transcribed_data])

    def test_line_far_from_its_time_stamp_is_moved_anyway(self):
        transcribed_data, corrected, lyrics, align, _ = self.arrange(36.0, 0.4)

        result = realign_to_synced_lyrics(transcribed_data, corrected, lyrics, align)

        self.assertEqual([round(d.start, 1) for d in result], [11.0, 12.0, 21.0, 22.0, 31.0, 32.0, 41.0, 42.0])

    def test_line_stays_if_it_is_not_found_at_its_time_stamp(self):
        transcribed_data, corrected, lyrics, _, _ = self.arrange(36.0, 0.9)

        def align(segments_to_align):
            return [TranscribedData(word=word + " ", start=38.0 + i, end=38.5 + i, confidence=0.9)
                    for segment in segments_to_align for i, word in enumerate(segment["text"].split())]

        result = realign_to_synced_lyrics(transcribed_data, corrected, lyrics, align)

        self.assertEqual([d.start for d in result], [d.start for d in transcribed_data])

    def test_line_that_was_not_heard_does_not_count_for_the_fit_of_the_time_stamps(self):
        # Only two of four lines were heard, both are where their time stamps say
        transcribed_data, corrected, lyrics, align, aligned_segments = self.arrange(36.0, 0.9)
        corrected.heard = [True, True, False, False, False, False, True, True]
        transcribed_data[2].start, transcribed_data[3].start = 26.0, 27.0

        result = realign_to_synced_lyrics(transcribed_data, corrected, lyrics, align)

        self.assertEqual([segment["text"] for segment in aligned_segments], ["three four", "five six"])
        self.assertEqual([round(d.start, 1) for d in result], [11.0, 12.0, 21.0, 22.0, 31.0, 32.0, 41.0, 42.0])

    def test_line_that_no_model_understands_is_placed_at_its_time_stamp(self):
        # The third line was not heard, and aligning it again finds it 4 seconds after its time stamp
        transcribed_data, corrected, lyrics, _, _ = self.arrange(36.0, 0.9)
        corrected.heard = [True, True, True, True, False, False, True, True]

        def align(segments_to_align):
            return [TranscribedData(word=word + " ", start=35.0 + i, end=35.5 + i, confidence=0.9)
                    for segment in segments_to_align for i, word in enumerate(segment["text"].split())]

        result = realign_to_synced_lyrics(transcribed_data, corrected, lyrics, align)

        # The heard lines mostly take a second per five letters ("three" to "four"): "five" lasts 0.8 seconds
        self.assertEqual([d.word for d in result[4:6]], ["five ", "six "])
        self.assertAlmostEqual(result[4].start, 31.0)
        self.assertAlmostEqual(result[4].end, 31.8)
        self.assertAlmostEqual(result[5].start, 31.8)
        self.assertAlmostEqual(result[5].end, 32.4)

    def test_lines_from_before_the_start_of_the_recording_are_removed(self):
        # The video lacks the first 15 seconds: the first line is not in it and was not heard
        transcribed_data, corrected, lyrics, align, _ = self.arrange(31.0, 0.9)
        for data in transcribed_data:
            data.start -= 16.0
            data.end -= 16.0
        corrected.heard = [False, False, True, True, True, True, True, True]

        result = realign_to_synced_lyrics(transcribed_data, corrected, lyrics, align)

        self.assertEqual([d.word for d in result], ["three ", "four ", "five ", "six ", "seven ", "eight "])

    def test_time_stamps_of_another_recording_are_ignored(self):
        transcribed_data, corrected, lyrics, align, aligned_segments = self.arrange(36.0, 0.9)
        for i, data in enumerate(transcribed_data):
            data.start += i * 3  # runs away from the time stamps

        result = realign_to_synced_lyrics(transcribed_data, corrected, lyrics, align)

        self.assertEqual(aligned_segments, [])
        self.assertEqual(result, transcribed_data)


if __name__ == "__main__":
    unittest.main()
