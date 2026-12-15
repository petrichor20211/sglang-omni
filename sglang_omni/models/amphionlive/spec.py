# SPDX-License-Identifier: Apache-2.0
"""AmphionLive model manifest, audio yield settings and decode presets."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from sglang_omni.models.amphionlive.json_fields import (
    optional_bool,
    optional_float,
    optional_int,
    require_int,
    require_str,
)
from sglang_omni.utils.json import JsonValue

DEFAULT_MAX_PATCHES = 500
DEFAULT_YIELD_AUDIO_BANDED = True

AMPHIONLIVE_MANIFEST_FILENAME = "amphionlive.json"
FRONTEND_CONTRACT_FILENAME = "frontend_contract.json"
DUPLEX_HEADS_FILENAME = "duplex_heads.safetensors"

ModelArchitectureType = Literal["qwen3_5_text", "qwen3"]
YieldReadoutMode = Literal["real", "null", "either"]

SUPPORTED_BACKBONE_MODEL_TYPES: tuple[ModelArchitectureType, ...] = (
    "qwen3_5_text",
    "qwen3",
)
SUPPORTED_YIELD_READOUT_MODES: tuple[YieldReadoutMode, ...] = (
    "real",
    "null",
    "either",
)


@dataclass(frozen=True, kw_only=True)
class YieldAudioSpec:
    """Architecture parameters for CausalAudioYieldHead."""

    audio_dim: int = 1024
    dim: int = 1024
    window_frames: int = 37
    num_layers: int = 4
    num_heads: int = 8
    ffn_mult: int = 4
    null_hidden: bool = True
    banded: bool = DEFAULT_YIELD_AUDIO_BANDED

    @classmethod
    def from_mapping(
        cls,
        raw_mapping: Mapping[str, object],
        *,
        banded: bool = DEFAULT_YIELD_AUDIO_BANDED,
    ) -> YieldAudioSpec:
        return cls(
            audio_dim=optional_int(raw_mapping, "audio_dim", cls.audio_dim),
            dim=optional_int(raw_mapping, "dim", cls.dim),
            window_frames=optional_int(raw_mapping, "window_frames", cls.window_frames),
            num_layers=optional_int(raw_mapping, "num_layers", cls.num_layers),
            num_heads=optional_int(raw_mapping, "num_heads", cls.num_heads),
            ffn_mult=optional_int(raw_mapping, "ffn_mult", cls.ffn_mult),
            null_hidden=optional_bool(raw_mapping, "null_hidden", cls.null_hidden),
            banded=banded,
        )


@dataclass(frozen=True, kw_only=True)
class DecodePresetSpec:
    """Turn-taking and yield-head decode thresholds for a checkpoint family."""

    yield_readout: YieldReadoutMode = "real"
    yield_threshold: float = 0.03
    yield_window: int = 3
    min_user_speech_frames: int = 3
    yield_speech_grace_frames: int = 3
    start_pad_bias: float = -1.5
    bias_window_start_frames: int = 10
    bias_window_end_frames: int = 38
    eos_threshold: float = 0.8

    @property
    def bias_window(self) -> tuple[int, int]:
        return (self.bias_window_start_frames, self.bias_window_end_frames)

    def with_overrides(self, overrides: Mapping[str, JsonValue]) -> DecodePresetSpec:
        readout = self.yield_readout
        if "yield_readout" in overrides and overrides["yield_readout"] is not None:
            raw_readout = require_str(overrides, "yield_readout")
            if raw_readout == "real":
                readout = "real"
            elif raw_readout == "null":
                readout = "null"
            elif raw_readout == "either":
                readout = "either"
            else:
                raise ValueError(f"Unsupported yield_readout {raw_readout!r}")
        else:
            pass

        bias_start = self.bias_window_start_frames
        bias_end = self.bias_window_end_frames
        if "bias_window" in overrides and overrides["bias_window"] is not None:
            raw_window = overrides["bias_window"]
            if not isinstance(raw_window, (list, tuple)) or len(raw_window) != 2:
                raise ValueError("bias_window must be a 2-element sequence of ints")
            else:
                first_frame, second_frame = raw_window[0], raw_window[1]
                if (
                    isinstance(first_frame, bool)
                    or not isinstance(first_frame, int)
                    or isinstance(second_frame, bool)
                    or not isinstance(second_frame, int)
                ):
                    raise ValueError("bias_window elements must be integers")
                else:
                    bias_start = first_frame
                    bias_end = second_frame
        else:
            pass

        return DecodePresetSpec(
            yield_readout=readout,
            yield_threshold=optional_float(
                overrides, "yield_threshold", self.yield_threshold
            ),
            yield_window=optional_int(overrides, "yield_window", self.yield_window),
            min_user_speech_frames=optional_int(
                overrides, "min_user_speech_frames", self.min_user_speech_frames
            ),
            yield_speech_grace_frames=optional_int(
                overrides,
                "yield_speech_grace_frames",
                self.yield_speech_grace_frames,
            ),
            start_pad_bias=optional_float(
                overrides, "start_pad_bias", self.start_pad_bias
            ),
            bias_window_start_frames=bias_start,
            bias_window_end_frames=bias_end,
            eos_threshold=optional_float(
                overrides, "eos_threshold", self.eos_threshold
            ),
        )

    @classmethod
    def from_mapping(cls, raw_mapping: Mapping[str, JsonValue]) -> DecodePresetSpec:
        return cls().with_overrides(raw_mapping)


DECODE_PRESET_V3 = DecodePresetSpec(
    yield_threshold=0.25,
    min_user_speech_frames=0,
    yield_speech_grace_frames=0,
    bias_window_start_frames=6,
)
DECODE_PRESET_V4_1 = DecodePresetSpec()


@dataclass(frozen=True, kw_only=True)
class AmphionLiveSpec:
    """Unified AmphionLive-1.0 serving manifest loaded from amphionlive.json."""

    model_dir: Path
    model_type: ModelArchitectureType
    hidden_size: int
    vocab_size: int
    pad_token_id: int
    im_start_token_id: int
    im_end_token_id: int
    tool_open_token_id: int
    tool_close_token_id: int
    speech_delay_frames: int = 1
    user_frame_lag: int = 1
    encoder_prime_frames: int = 76
    att_context_size: tuple[int, int] = (56, 1)
    encoder_dim: int = 1024
    fusion_dim: int = 1024
    fusion_window_frames: int = 37
    open_user_norm: bool = False
    yield_audio: YieldAudioSpec | None = None
    fused_call_after_reply: bool = True
    header_frames: int = 0
    decode_preset: DecodePresetSpec = field(default_factory=DecodePresetSpec)
    frontend_contract_sha256: str | None = None

    @property
    def left_context_frames(self) -> int:
        return self.att_context_size[0]

    @property
    def num_lookahead_tokens(self) -> int:
        return self.att_context_size[1]

    @property
    def is_hybrid_backbone(self) -> bool:
        return self.model_type == "qwen3_5_text"

    @property
    def encoder_dir(self) -> Path:
        return self.model_dir / "encoder"

    @property
    def duplex_heads_path(self) -> Path:
        return self.model_dir / DUPLEX_HEADS_FILENAME

    @property
    def frontend_contract_path(self) -> Path:
        return self.model_dir / FRONTEND_CONTRACT_FILENAME

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> AmphionLiveSpec:
        resolved_dir = Path(model_dir).expanduser().resolve()
        manifest_path = resolved_dir / AMPHIONLIVE_MANIFEST_FILENAME
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"AmphionLive manifest not found at {manifest_path}"
            )
        else:
            pass
        raw_manifest: JsonValue = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(raw_manifest, dict):
            raise ValueError(f"Expected JSON object in {manifest_path}")
        else:
            pass

        raw_model_type = require_str(raw_manifest, "model_type")
        model_type: ModelArchitectureType
        if raw_model_type == "qwen3_5_text":
            model_type = "qwen3_5_text"
        elif raw_model_type == "qwen3":
            model_type = "qwen3"
        else:
            raise ValueError(
                f"Unsupported AmphionLive model_type {raw_model_type!r}; "
                f"expected one of {SUPPORTED_BACKBONE_MODEL_TYPES}"
            )

        raw_att_context = raw_manifest.get(
            "att_context_size", list(cls.att_context_size)
        )
        if not isinstance(raw_att_context, list) or len(raw_att_context) != 2:
            raise ValueError("att_context_size must be a 2-element list of integers")
        else:
            left_context, right_context = raw_att_context[0], raw_att_context[1]
            if (
                isinstance(left_context, bool)
                or not isinstance(left_context, int)
                or isinstance(right_context, bool)
                or not isinstance(right_context, int)
            ):
                raise ValueError("att_context_size elements must be integers")
            else:
                att_context_size = (left_context, right_context)

        raw_yield_config = raw_manifest.get("yield_audio_config")
        yield_audio_banded = optional_bool(
            raw_manifest, "yield_audio_banded", YieldAudioSpec.banded
        )
        if raw_yield_config is None:
            yield_audio: YieldAudioSpec | None = None
        elif isinstance(raw_yield_config, Mapping):
            yield_audio = YieldAudioSpec.from_mapping(
                raw_yield_config, banded=yield_audio_banded
            )
        else:
            raise ValueError("yield_audio_config must be a JSON object or null")

        raw_decode_preset = raw_manifest.get("decode_preset")
        default_preset = (
            DECODE_PRESET_V4_1
            if yield_audio is not None and yield_audio.null_hidden
            else DECODE_PRESET_V3
        )
        if raw_decode_preset is None:
            decode_preset = default_preset
        elif isinstance(raw_decode_preset, Mapping):
            decode_preset = default_preset.with_overrides(raw_decode_preset)
        else:
            raise ValueError("decode_preset must be a JSON object or null")

        raw_contract_hash = raw_manifest.get("frontend_contract_sha256")
        if raw_contract_hash is None:
            frontend_contract_sha256: str | None = None
        elif isinstance(raw_contract_hash, str):
            frontend_contract_sha256 = raw_contract_hash
        else:
            raise ValueError("frontend_contract_sha256 must be a string or null")

        return cls(
            model_dir=resolved_dir,
            model_type=model_type,
            hidden_size=require_int(raw_manifest, "hidden_size"),
            vocab_size=require_int(raw_manifest, "vocab_size"),
            pad_token_id=require_int(raw_manifest, "pad_id"),
            im_start_token_id=require_int(raw_manifest, "im_start_id"),
            im_end_token_id=require_int(raw_manifest, "im_end_id"),
            tool_open_token_id=require_int(raw_manifest, "tool_open_id"),
            tool_close_token_id=require_int(raw_manifest, "tool_close_id"),
            speech_delay_frames=optional_int(
                raw_manifest, "speech_delay_frames", cls.speech_delay_frames
            ),
            user_frame_lag=optional_int(
                raw_manifest, "user_frame_lag", cls.user_frame_lag
            ),
            encoder_prime_frames=optional_int(
                raw_manifest, "encoder_prime_frames", cls.encoder_prime_frames
            ),
            att_context_size=att_context_size,
            encoder_dim=optional_int(raw_manifest, "encoder_dim", cls.encoder_dim),
            fusion_dim=optional_int(raw_manifest, "fusion_dim", cls.fusion_dim),
            fusion_window_frames=optional_int(
                raw_manifest, "fusion_window_frames", cls.fusion_window_frames
            ),
            open_user_norm=optional_bool(
                raw_manifest, "open_user_norm", cls.open_user_norm
            ),
            yield_audio=yield_audio,
            fused_call_after_reply=optional_bool(
                raw_manifest, "fused_call_after_reply", cls.fused_call_after_reply
            ),
            header_frames=optional_int(
                raw_manifest, "header_frames", cls.header_frames
            ),
            decode_preset=decode_preset,
            frontend_contract_sha256=frontend_contract_sha256,
        )
