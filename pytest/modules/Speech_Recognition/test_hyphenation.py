"""Tests for hyphenation.py"""

import unittest
from unittest.mock import MagicMock, patch

import requests

from src.modules.Speech_Recognition.hyphenation import hyphenation, hyphenate_each_word, language_check
from src.modules.Speech_Recognition.TranscribedData import TranscribedData
from hyphen import Hyphenator, dictools


class TestHypenation(unittest.TestCase):

    def test_hypenation(self):
        """Test case for hyphenation function."""

        # prepare test
        installed = dictools.list_installed()
        for lang in installed:
            dictools.uninstall(lang)

        assert hyphenation("darkness", Hyphenator("en")) == ["dark", "ness"]
        assert hyphenation("Hombre", Hyphenator("es")) == ["Hom", "bre"]
        assert hyphenation("begegnen", Hyphenator("de_DE")) == ["be", "geg", "nen"]
        assert hyphenation(".b,e~g'eg*nen, ", Hyphenator("de_DE")) == [".b,e", "~g'eg", "*nen, "]
        assert hyphenation("Abend, ", Hyphenator("de_AT")) == None
        assert hyphenation("Abend.", Hyphenator("de_AT")) == None

    @patch('hyphen.dictools.list_installed')
    def test_language_check_has_installed_language(self, mock_list_installed):
        mock_list_installed.return_value = ['de', 'de_DE', 'en', 'en_US', 'en_GB']
        assert language_check("en") == "en_US"
        assert language_check("de") == "de_DE"

    @patch('hyphen.dictools.list_installed')
    def test_language_check_not_installed_language(self, mock_list_installed):
        mock_list_installed.return_value = []
        assert language_check("fr") == "fr_FR"
        assert language_check("de") == "de"
        assert language_check("none") == None

    @patch('src.modules.Speech_Recognition.hyphenation.dictools')
    @patch('src.modules.Speech_Recognition.hyphenation.requests.get')
    @patch('src.modules.Speech_Recognition.hyphenation.Hyphenator')
    def test_dictionary_in_subfolder_is_installed(self, mock_hyphenator, mock_get, mock_dictools):
        """pyhyphen does not find the French dictionary, it has to be installed from its subfolder."""
        mock_dictools.list_installed.return_value = ['fr_FR']
        mock_dictools.DEFAULT_REPOSITORY = "https://repo/"
        hyphenator = MagicMock()
        hyphenator.syllables.return_value = ["par", "fait"]
        mock_hyphenator.side_effect = [requests.HTTPError(), hyphenator]

        result = hyphenate_each_word("fr", [TranscribedData(word="parfait ")])

        mock_get.assert_called_once_with("https://repo/fr_FR/dictionaries/hyph_fr.dic", timeout=30)
        mock_dictools.Dictionaries.return_value.add.assert_called_once_with(
            "fr_FR", mock_get.return_value.content, ["fr_FR"], "https://repo/fr_FR/dictionaries/hyph_fr.dic")
        assert result == [["par", "fait "]]


if __name__ == "__main__":
    unittest.main()
