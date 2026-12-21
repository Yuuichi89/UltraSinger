"""Separate vocals from audio"""
import logging
import os
import subprocess
from enum import Enum

import demucs.separate
import torch

from modules.console_colors import (
    ULTRASINGER_HEAD,
    blue_highlighted,
    red_highlighted, green_highlighted,
)
from modules.os_helper import check_file_exists

class DemucsModel(Enum):
    HTDEMUCS = "htdemucs"           # first version of Hybrid Transformer Demucs. Trained on MusDB + 800 songs. Default model.
    HTDEMUCS_FT = "htdemucs_ft"     # fine-tuned version of htdemucs, separation will take 4 times more time but might be a bit better. Same training set as htdemucs.
    HTDEMUCS_6S = "htdemucs_6s"     # 6 sources version of htdemucs, with piano and guitar being added as sources. Note that the piano source is not working great at the moment.
    HDEMUCS_MMI = "hdemucs_mmi"     # Hybrid Demucs v3, retrained on MusDB + 800 songs.
    MDX = "mdx"                     # trained only on MusDB HQ, winning model on track A at the MDX challenge.
    MDX_EXTRA = "mdx_extra"         # trained with extra training data (including MusDB test set), ranked 2nd on the track B of the MDX challenge.
    MDX_Q = "mdx_q"                 # quantized version of the previous models. Smaller download and storage but quality can be slightly worse.
    MDX_EXTRA_Q = "mdx_extra_q"     # quantized version of mdx_extra. Smaller download and storage but quality can be slightly worse.
    SIG = "SIG"                     # Placeholder for a single model from the model zoo.

class Separator(Enum):
    DEMUCS = "demucs"            # fast, also on a cpu
    BS_ROFORMER = "bs_roformer"  # cleaner vocals, so the lyrics are transcribed better. Needs a gpu to be fast.


BS_ROFORMER_MODEL_FILE = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"


def separate_audio_with_roformer(input_file_path: str, output_folder: str) -> None:
    """Separate vocals from audio with BS-RoFormer. Creates vocals.wav and no_vocals.wav in the output folder."""
    # Imported here because it takes a while and is only needed for this separator
    from audio_separator.separator import Separator as AudioSeparator

    print(
        f"{ULTRASINGER_HEAD} Separating vocals from audio with {blue_highlighted('BS-RoFormer')}."
    )

    os.makedirs(output_folder, exist_ok=True)
    # audio-separator can not read every audio format (e.g. opus), ffmpeg can
    wav_path = os.path.join(output_folder, "input.wav")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", input_file_path, "-vn", "-ac", "2", "-ar", "44100", wav_path],
        check=True,
    )
    try:
        separator = AudioSeparator(
            output_dir=output_folder,
            model_file_dir=os.path.join(torch.hub.get_dir(), "audio-separator"),
            log_level=logging.WARNING,
        )
        separator.load_model(model_filename=BS_ROFORMER_MODEL_FILE)
        separator.separate(wav_path, {"Vocals": "vocals", "Instrumental": "no_vocals"})
    finally:
        os.remove(wav_path)


def separate_audio(input_file_path: str, output_folder: str, model: DemucsModel, device="cpu") -> None:
    """Separate vocals from audio with demucs."""

    print(
        f"{ULTRASINGER_HEAD} Separating vocals from audio with {blue_highlighted('demucs')} with model {blue_highlighted(model.value)} and {red_highlighted(device)} as worker."
    )

    demucs.separate.main(
        [
            "--two-stems", "vocals",
            "-d", f"{device}",
            "--float32",
            "-n",
            model.value,
            "--out", f"{os.path.join(output_folder, 'separated')}",
            f"{input_file_path}",
        ]
    )

def separate_vocal_from_audio(cache_folder_path: str,
                              audio_output_file_path: str,
                              use_separated_vocal: bool,
                              create_karaoke: bool,
                              pytorch_device: str,
                              model: DemucsModel,
                              skip_cache: bool = False,
                              separator: Separator = Separator.DEMUCS) -> str:
    """Separate vocal from audio"""
    demucs_output_folder = os.path.splitext(os.path.basename(audio_output_file_path))[0]
    model_name = model.value if separator == Separator.DEMUCS else separator.value
    audio_separation_path = os.path.join(cache_folder_path, "separated", model_name, demucs_output_folder)

    vocals_path = os.path.join(audio_separation_path, "vocals.wav")
    instrumental_path = os.path.join(audio_separation_path, "no_vocals.wav")
    if use_separated_vocal or create_karaoke:
        cache_available = check_file_exists(vocals_path) and check_file_exists(instrumental_path)
        if skip_cache or not cache_available:
            if separator == Separator.BS_ROFORMER:
                separate_audio_with_roformer(audio_output_file_path, audio_separation_path)
            else:
                separate_audio(audio_output_file_path, cache_folder_path, model, pytorch_device)
        else:
            print(f"{ULTRASINGER_HEAD} {green_highlighted('cache')} reusing cached separated vocals")

    return audio_separation_path
