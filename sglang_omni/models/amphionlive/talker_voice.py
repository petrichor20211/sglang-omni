# SPDX-License-Identifier: Apache-2.0
"""Resolve AmphionLive voice inputs for the dots speaker encoder."""

from __future__ import annotations

from pathlib import Path

import torch

from sglang_omni.models.amphionlive.talker_utils import (
    SPEAKER_SAMPLE_RATE_HZ,
    load_reference_waveform_16k,
    resolve_voice_path,
)
from sglang_omni.models.dots_tts.codec import DotsReferenceEncoder
from sglang_omni.preprocessing.cache_key import hash_bytes, reference_path_cache_key


class AmphionLiveVoiceCache:
    """Speaker embeddings of named voices, WAV paths, and uploaded reference audio through the bounded shared reference cache."""

    def __init__(
        self, reference_encoder: DotsReferenceEncoder, *, voices_dir: Path | None
    ) -> None:
        self.reference_encoder: DotsReferenceEncoder = reference_encoder
        self.voices_dir: Path | None = voices_dir

    def get_speaker_embedding(
        self, voice: str, reference_audio: bytes | None = None
    ) -> torch.Tensor:
        reference: Path | bytes
        if reference_audio is None:
            reference = resolve_voice_path(voice, self.voices_dir)
            reference_key = reference_path_cache_key(reference)
        else:
            reference = reference_audio
            reference_key = f"clone:{hash_bytes(reference_audio)}"
        return self.reference_encoder.encode_speaker_from_loader(
            reference_key,
            lambda: (load_reference_waveform_16k(reference), SPEAKER_SAMPLE_RATE_HZ),
        )
