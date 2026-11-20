"""Whisper Speech Recognition Module"""
import os
import inspect
import textwrap

# Set environment variable to handle cuDNN loading issues
# CUDA_MODULE_LOADING=LAZY allows PyTorch to continue even if some cuDNN modules are not found
#os.environ['CUDA_MODULE_LOADING'] = 'LAZY'

import torch

# Fix for PyTorch 2.6+ compatibility with omegaconf and old models
# MUST be done before importing whisperx or any other modules that use torch.load
# Monkey-patch torch.load to use weights_only=False for compatibility with older models
# This is necessary because PyTorch 2.6+ changed the default to weights_only=True
# but WhisperX/Pyannote models were saved with pickle and require weights_only=False
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    # Force weights_only=False regardless of what was passed
    kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

import whisperx
from enum import Enum
from torch.cuda import OutOfMemoryError

from modules.Lyrics.lyrics_correction import correct_transcription, parse_lyrics, realign_to_synced_lyrics
from modules.Speech_Recognition.TranscriptionResult import TranscriptionResult
from modules.console_colors import ULTRASINGER_HEAD, blue_highlighted, red_highlighted
from modules.Speech_Recognition.TranscribedData import TranscribedData, from_whisper

#Addition for numbers to words
import re
import ast
from num2words import num2words

#Addition for numbers to words
re_split_preserve_space = re.compile(r'(\d+|\W+|\w+)')


MEMORY_ERROR_MESSAGE = f"{ULTRASINGER_HEAD} {blue_highlighted('whisper')} ran out of GPU memory; reduce --whisper_batch_size or force usage of cpu with --force_cpu"

# whisperx aligns these languages with small "base" wav2vec2 models by default. They are
# trained on speech and emit next to nothing on sung, sustained vowels, which smears the
# words over the wrong notes. The large XLSR models hear singing far more reliably.
DEFAULT_ALIGN_MODELS = {
    "de": "jonatasgrosman/wav2vec2-large-xlsr-53-german",
    "en": "WAV2VEC2_ASR_LARGE_LV60K_960H",
    "es": "jonatasgrosman/wav2vec2-large-xlsr-53-spanish",
    "fr": "jonatasgrosman/wav2vec2-large-xlsr-53-french",
    "it": "jonatasgrosman/wav2vec2-large-xlsr-53-italian",
}


# Where nobody sings, whisper tends to write what it was trained on for such places: a label
# for the sound or the credits of a subtitle file. Nothing of that is sung.
SOUND_LABELS = {"music", "musik", "musique", "música", "musica", "intro", "outro", "instrumental",
                "applause", "applaus", "applaudissements"}
SUBTITLE_CREDITS = ("amara.org", "untertitel", "sous-titres", "subtitles by", "subtítulos")
# Whisper learned from videos and writes their sign-off into silence or noise
VIDEO_SIGN_OFFS = ("nächsten video", "next video", "thanks for watching", "danke fürs zuschauen",
                   "prochaine vidéo", "merci d'avoir regardé")


def remove_labels(segments: list[dict]) -> list[dict]:
    """Remove segments that only label a sound (e.g. "Music"), credit a subtitle file or sign off a video"""
    remaining = []
    for segment in segments:
        text = segment["text"].lower()
        words = re.findall(r"\w+", text)
        if words and all(word in SOUND_LABELS for word in words):
            continue
        if any(phrase in text for phrase in SUBTITLE_CREDITS + VIDEO_SIGN_OFFS):
            continue
        remaining.append(segment)
    return remaining


# Put in front of the text of every segment before it is aligned (a "word" without letters)
ONSET_MARK = "¶"
# Below this confidence (0 to 1) of all words of a segment, the alignment found nothing in the audio
MIN_ALIGNMENT_CONFIDENCE = 0.1


class WhisperModel(Enum):
    """Whisper model"""
    TINY = "tiny"
    BASE = "base"
    SMALL = "small"
    MEDIUM = "medium"
    LARGE_V1 = "large-v1"
    LARGE_V2 = "large-v2"
    LARGE_V3 = "large-v3"

#Addition for numbers to words (Using previous code from louispan in PR#135)
def number_to_words(line,language='en'):
    # https://github.com/m-bain/whisperX
    # Transcript words which do not contain characters in the alignment models dictionary e.g. "2014." or "£13.60" cannot be aligned and therefore are not given a timing.
    # Therefore, convert numbers to words
    out_tokens = []
    in_tokens = re_split_preserve_space.findall(line)
    for token in in_tokens:
        try:
            num = ast.literal_eval(token)
            try:
                out_tokens.append(num2words(num, lang=language))
            except NotImplementedError:
                print(
                    f"{ULTRASINGER_HEAD} {red_highlighted('Error:')} Unknown language for number transcription. Keeping number as numeric characters for line: {line}, token: {token}"
                )
        except Exception:
            out_tokens.append(token)
    return ''.join(out_tokens) 

def replace_code_lines(source, start_token, end_token,
                       replacement, escape_tokens=True):
    """Replace the source code between `start_token` and `end_token`
    in `source` with `replacement`. The `start_token` portion is included
    in the replaced code. If `escape_tokens` is True (default),
    escape the tokens to avoid them being treated as a regular expression."""

    if escape_tokens:
        start_token = re.escape(start_token)
        end_token = re.escape(end_token)

    def replace_with_indent(match):
        indent = match.group(1)
        return textwrap.indent(replacement, indent)

    return re.sub(r"^(\s+)({}[\s\S]+?)(?=^\1{})".format(start_token, end_token),
                  replace_with_indent, source, flags=re.MULTILINE)

def transcribe_with_whisper(
    audio_path: str,
    model: WhisperModel,
    device="cpu",
    alignment_model: str = None,
    batch_size: int = 16,
    compute_type: str = None,
    language: str = None,
    keep_numbers: bool = False,
    lyrics: list[str] = None,
) -> TranscriptionResult:
    """Transcribe with whisper

    lyrics: Known lyrics of the song, if there are any. The ones that fit what was heard
            best replace the transcribed text.
    """
    # Info: Regardless of the audio sampling rate used in the original audio file, whisper resample the audio signal to 16kHz (via ffmpeg). So the standard input from (44.1 or 48 kHz) should work.
    print(
        f"{ULTRASINGER_HEAD} Loading {blue_highlighted('whisper')} with model {blue_highlighted(model.value)} and {red_highlighted(device)} as worker"
    )
    if alignment_model is not None:
        print(f"{ULTRASINGER_HEAD} using alignment model {blue_highlighted(alignment_model)}")

    # Fixme: Why it is not none for cpu?
    #compute_type = "int8"
    if compute_type is None:
        compute_type = "float16" if device == "cuda" else "int8"

    try:
        torch.cuda.empty_cache()
        loaded_whisper_model = whisperx.load_model(
            model.value, language=language, device=device, compute_type=compute_type
        )

        audio = whisperx.load_audio(audio_path)

        print(f"{ULTRASINGER_HEAD} Transcribing {audio_path}")

        result = loaded_whisper_model.transcribe(
            audio, batch_size=batch_size, language=language
        )

        detected_language = result["language"]
        if language is None:
            language = detected_language

        # load alignment model and metadata
        if alignment_model is None:
            alignment_model = DEFAULT_ALIGN_MODELS.get(language)
            if alignment_model is not None:
                print(f"{ULTRASINGER_HEAD} using alignment model {blue_highlighted(alignment_model)}")
        try:
            model_a, metadata = whisperx.load_align_model(
                language_code=language, device=device, model_name=alignment_model
            )
        except ValueError as ve:
            print(
                f"{red_highlighted(f'{ve}')}"
                f"\n"
                f"{ULTRASINGER_HEAD} {red_highlighted('Error:')} Unknown language. "
                f"Try add it with --align_model [huggingface]."
            )
            raise ve

        segments = remove_labels(result["segments"])

        #Addition for numbers to words (Using previous code from louispan in PR#135)
        convert_numbers = None
        if keep_numbers == False:
            convert_numbers = lambda text: number_to_words(text, language)
            for obj in segments:
                obj["text"] = convert_numbers(obj["text"])

        # Of all lyrics that fit, take the ones that contain the most of what was heard
        # (a shorter version of a song fits just as well, but lacks a part of it)
        known_lyrics, corrected = None, None
        for lyrics_text in lyrics or []:
            candidate_lyrics = parse_lyrics(lyrics_text, convert_numbers)
            candidate = correct_transcription(segments, candidate_lyrics)
            if candidate is not None and (corrected is None or candidate.heard_words > corrected.heard_words):
                known_lyrics, corrected = candidate_lyrics, candidate
        if corrected is not None:
            print(f"{ULTRASINGER_HEAD} Correcting transcription with the lyrics ({blue_highlighted(f'{corrected.coverage:.0%}')} of their words were heard)")
            segments = corrected.segments

        # align whisper output
        def align(segments_to_align: list[dict]) -> list[TranscribedData]:
            # whisperx lets the first letter of a segment begin where the segment begins, whenever
            # it is really sung. With a mark in front of the text the mark takes that place.
            segments_to_align = [{**segment, "text": f"{ONSET_MARK} {segment['text'].strip()}"}
                                 for segment in segments_to_align]
            result_aligned = whisperx.align(
                segments_to_align,
                model_a,
                metadata,
                audio,
                device,
                return_char_alignments=True,
            )
            return convert_to_transcribed_data(result_aligned)

        transcribed_data = align(segments)
        if corrected is not None:
            if len(transcribed_data) == len(corrected.lines):
                for word, line in zip(transcribed_data, corrected.lines):
                    word.is_unconfirmed = line is None
            transcribed_data = realign_to_synced_lyrics(transcribed_data, corrected, known_lyrics, align)

        return TranscriptionResult(transcribed_data, detected_language)
    except ValueError as value_error:
        # Restore original torch.load in case of error
        torch.load = _original_torch_load

        if (
            "Requested float16 compute type, but the target device or backend do not support efficient float16 computation."
            in str(value_error.args[0])
        ):
            print(value_error)
            print(
                f"{ULTRASINGER_HEAD} Your GPU does not support efficient float16 computation; run UltraSinger with '--whisper_compute_type int8'"
            )

        raise value_error
    except OutOfMemoryError as oom_exception:
        # Restore original torch.load in case of error
        torch.load = _original_torch_load

        print(oom_exception)
        print(MEMORY_ERROR_MESSAGE)
        raise oom_exception
    except Exception as exception:
        # Restore original torch.load in case of error
        torch.load = _original_torch_load

        if "CUDA failed with error out of memory" in str(exception.args[0]):
            print(exception)
            print(MEMORY_ERROR_MESSAGE)
        raise exception
    finally:
        # Restore original torch.load after models are loaded
        # This ensures other modules (like pitch detection) are not affected by the monkey-patch
        torch.load = _original_torch_load


def __words_from_chars(chars: list[dict]) -> list[list[dict]]:
    """Group the aligned characters of a segment into words (split at spaces)"""
    words = []
    current = []
    for char in chars:
        if char.get("char") == " ":
            if current:
                words.append(current)
            current = []
        else:
            current.append(char)
    if current:
        words.append(current)
    return words


def __apply_char_timings(vtd: TranscribedData, word_chars: list[dict]) -> None:
    """Take the word timing from its letters and remember when each letter starts.

    Punctuation is not part of the alignment model's alphabet. whisperx aligns it as a
    wildcard that soaks up whatever comes after the word (silence, even the beginning of
    the next word), so only the letters define where a word starts and ends.
    """
    letters = [c for c in word_chars if c["char"].isalnum()]
    timed = [c for c in letters if "start" in c and "end" in c]
    if not timed:
        return
    vtd.start = timed[0]["start"]
    vtd.end = max(timed[-1]["end"], vtd.start)
    vtd.char_starts = [c.get("start") for c in letters]


def __anchor_failed_alignment(words: list[TranscribedData], segment_start: float) -> None:
    """Let the words of a segment begin with the segment if they could not be aligned at all.

    For a voice that the alignment model does not understand (e.g. pitched up) it finds
    no letter in the audio and crams all words into the end of the segment. All that is
    known then is that they are sung somewhere in the segment, from its beginning on.
    """
    if words and segment_start is not None:
        confidence = sum(word.confidence or 0 for word in words) / len(words)
        if confidence < MIN_ALIGNMENT_CONFIDENCE and words[0].start > segment_start:
            words[0].start = segment_start


def convert_to_transcribed_data(result_aligned):
    transcribed_data = []
    segment_start = None  # of the segment that was given to the alignment (begins with the onset mark)
    segment_position = 0
    for segment in result_aligned["segments"]:
        chars_per_word = __words_from_chars(segment.get("chars") or [])
        has_char_timings = len(chars_per_word) == len(segment["words"])
        for word_index, obj in enumerate(segment["words"]):
            if obj["word"] == ONSET_MARK:
                __anchor_failed_alignment(transcribed_data[segment_position:], segment_start)
                segment_start = obj.get("start")
                segment_position = len(transcribed_data)
                continue
            if not any(char.isalnum() for char in obj["word"]):
                # Punctuation that whisperx cut off a word at the end of a sentence
                continue
            vtd = from_whisper(obj)  # create custom Word object
            if has_char_timings and "start" in obj and "end" in obj:
                __apply_char_timings(vtd, chars_per_word[word_index])
            vtd.word = vtd.word + " "  # add space to end of word
            if "start" not in obj or "end" not in obj:
                #Addition for numbers to words (Using previous code from louispan in PR#135)
                if len(transcribed_data) == 0: # if the first word doesn't have any timing data
                    vtd.start = 0.0
                    vtd.end = 0.1
                    msg = f'Error: There is no timestamp for word: "{obj["word"]}". ' \
                        f'Fixing it by placing it at beginning. At start: {vtd.start} end: {vtd.end}. Fix it manually!'
                else:
                    previous = transcribed_data[-1] if len(transcribed_data) != 0 else TranscribedData()
                    vtd.start = previous.end + 0.1
                    vtd.end = previous.end + 0.2
                    msg = f'Error: There is no timestamp for word: "{obj["word"]}". ' \
                          f'Fixing it by placing it after the previous word: "{previous.word}". At start: {vtd.start} end: {vtd.end}. Fix it manually!'
                print(f"{red_highlighted(msg)}")
            transcribed_data.append(vtd)  # and add it to list
    __anchor_failed_alignment(transcribed_data[segment_position:], segment_start)
    return transcribed_data
