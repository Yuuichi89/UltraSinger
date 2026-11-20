"""Tests for lyrics_client.py"""

import unittest
from unittest.mock import patch

import requests

from src.modules.Lyrics.lyrics_client import search_lyrics


class SearchLyricsTest(unittest.TestCase):
    @patch("src.modules.Lyrics.lyrics_client.requests.get")
    def test_version_with_the_closest_duration_wins(self, mock_get):
        mock_get.return_value.json.return_value = [
            {"artistName": "Artist", "trackName": "Song (Live)", "duration": 300, "plainLyrics": "live"},
            {"artistName": "Artist", "trackName": "Song", "duration": 181, "plainLyrics": "studio",
             "syncedLyrics": None},
            {"artistName": "Artist", "trackName": "Song", "duration": 180, "plainLyrics": None},
            {"artistName": "Artist", "trackName": "Song", "duration": 180, "plainLyrics": "x", "instrumental": True},
        ]

        lyrics = search_lyrics("Song", "Artist", 180.4)

        self.assertEqual(lyrics, ["studio", "live"])
        self.assertEqual(mock_get.call_args.kwargs["params"], {"track_name": "Song", "artist_name": "Artist"})

    @patch("src.modules.Lyrics.lyrics_client.requests.get")
    def test_synced_lyrics_are_preferred(self, mock_get):
        mock_get.return_value.json.return_value = [
            {"artistName": "Artist", "trackName": "Song", "duration": 180, "plainLyrics": "words",
             "syncedLyrics": "[00:01.00] words"},
        ]

        self.assertEqual(search_lyrics("Song", "Artist", 180), ["[00:01.00] words"])

    @patch("src.modules.Lyrics.lyrics_client.requests.get")
    def test_unknown_artist_is_not_searched(self, mock_get):
        mock_get.return_value.json.return_value = []

        lyrics = search_lyrics("Song", "Unknown Artist")

        self.assertEqual(lyrics, [])
        self.assertEqual(mock_get.call_args.kwargs["params"], {"track_name": "Song"})

    @patch("src.modules.Lyrics.lyrics_client.requests.get")
    def test_failed_search_finds_nothing(self, mock_get):
        mock_get.side_effect = requests.ConnectionError("offline")

        self.assertEqual(search_lyrics("Song", "Artist"), [])


if __name__ == "__main__":
    unittest.main()
