"""Tests for separation.py"""

import os
import unittest
from unittest.mock import patch

from src.modules.Audio.separation import DemucsModel, Separator, separate_vocal_from_audio


class SeparateVocalFromAudioTest(unittest.TestCase):
    @patch("src.modules.Audio.separation.check_file_exists", return_value=False)
    @patch("src.modules.Audio.separation.separate_audio_with_roformer")
    @patch("src.modules.Audio.separation.separate_audio")
    def test_demucs_separates_into_the_folder_of_its_model(self, mock_demucs, mock_roformer, _):
        path = separate_vocal_from_audio("cache", "song.mp3", True, True, "cpu", DemucsModel.HTDEMUCS_FT)

        self.assertEqual(path, os.path.join("cache", "separated", "htdemucs_ft", "song"))
        mock_demucs.assert_called_once_with("song.mp3", "cache", DemucsModel.HTDEMUCS_FT, "cpu")
        mock_roformer.assert_not_called()

    @patch("src.modules.Audio.separation.check_file_exists", return_value=False)
    @patch("src.modules.Audio.separation.separate_audio_with_roformer")
    @patch("src.modules.Audio.separation.separate_audio")
    def test_roformer_separates_into_its_own_folder(self, mock_demucs, mock_roformer, _):
        path = separate_vocal_from_audio("cache", "song.mp3", True, True, "cuda", DemucsModel.HTDEMUCS,
                                         separator=Separator.BS_ROFORMER)

        self.assertEqual(path, os.path.join("cache", "separated", "bs_roformer", "song"))
        mock_roformer.assert_called_once_with("song.mp3", path)
        mock_demucs.assert_not_called()

    @patch("src.modules.Audio.separation.check_file_exists", return_value=True)
    @patch("src.modules.Audio.separation.separate_audio_with_roformer")
    @patch("src.modules.Audio.separation.separate_audio")
    def test_cached_separation_is_reused(self, mock_demucs, mock_roformer, _):
        separate_vocal_from_audio("cache", "song.mp3", True, True, "cuda", DemucsModel.HTDEMUCS,
                                  separator=Separator.BS_ROFORMER)

        mock_roformer.assert_not_called()
        mock_demucs.assert_not_called()


if __name__ == "__main__":
    unittest.main()
