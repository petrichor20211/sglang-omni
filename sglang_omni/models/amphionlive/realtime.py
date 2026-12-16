# SPDX-License-Identifier: Apache-2.0
"""AmphionLive realtime deployment, session setup and input sequencing."""

from __future__ import annotations

import asyncio
import base64
import io
import wave
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Protocol

from pydantic import JsonValue

from sglang_omni.client.client import Client
from sglang_omni.models.amphionlive.config import AmphionLivePipelineConfig
from sglang_omni.models.amphionlive.frame_payloads import (
    AMPHIONLIVE_INSERT_FORMAT,
    AMPHIONLIVE_OUTPUT_FORMAT,
    FRAME_DURATION_MS,
    FRAME_SAMPLES,
    INPUT_SAMPLE_RATE_HZ,
    OUTPUT_SAMPLE_RATE_HZ,
    PCM16_BYTES_PER_SAMPLE,
    InsertPayload,
)
from sglang_omni.models.amphionlive.frontend_contract import FrontendContract
from sglang_omni.models.amphionlive.realtime_events import AmphionLiveOutputConverter
from sglang_omni.models.amphionlive.spec import AmphionLiveSpec
from sglang_omni.models.amphionlive.talker_utils import (
    VOICE_FILENAME_SUFFIXES,
    decode_voice_clone_audio,
)
from sglang_omni.models.amphionlive.thinker_state import DEFAULT_REPLAY_MAX_FRAMES
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import (
    OutputChunk,
    SessionIdentity,
    SessionLimits,
    TimedChunk,
)
from sglang_omni.serve.realtime.adapters import CoordinatorAdapter
from sglang_omni.serve.realtime.manager import (
    RealtimeDeployment,
    runtime_limits_for_pipeline,
)
from sglang_omni.serve.realtime.output import OutputEvent, TurnFailure
from sglang_omni.serve.realtime.schema import AudioReference, SessionConfiguration
from sglang_omni.serve.realtime.types import (
    Capabilities,
    ProtocolError,
    RuntimeLimits,
    Unit,
    samples_to_ms,
)

MAX_CALL_OUTPUT_CHARACTERS = 3000
AMPHIONLIVE_MAX_OUTPUT_CHUNKS = 1024
AMPHIONLIVE_MAX_OUTPUT_BYTES = 32 * 1024 * 1024
WARMUP_UNITS_PER_SESSION = 4


def strip_voice_suffix(stem: str) -> str:
    return next(
        stem.removesuffix(suffix)
        for suffix in VOICE_FILENAME_SUFFIXES
        if stem.endswith(suffix)
    )


def discover_packaged_voices(model_path: str) -> tuple[str, ...]:
    """Return canonical voice names discovered under model_path/voices."""
    voices_directory = Path(model_path).expanduser() / "voices"
    if not voices_directory.is_dir():
        return ()
    else:
        pass
    discovered = sorted(
        {
            strip_voice_suffix(voice_file.stem)
            for voice_file in voices_directory.glob("*.wav")
            if voice_file.stem
        }
    )
    return tuple(discovered)


def build_session_request(
    pipeline_config: AmphionLivePipelineConfig,
    session_config: SessionConfiguration,
) -> OmniRequest:
    """Translate a realtime SessionConfiguration into an AmphionLive open request."""
    extension = session_config.get("sglang", {})
    selected_voice = extension.get("voice") or pipeline_config.default_voice
    reference_field = (
        "tts_reference_audio"
        if extension.get("tts_reference_audio")
        else "reference_audio"
    )
    reference_audio = extension.get(reference_field)
    if reference_audio is None:
        reference_audio_bytes = None
    else:
        reference_audio_bytes = reference_audio.data
        # note (bianyutong): The Talker decodes the reference when the session opens, where a failure closes the session as internal; checking here keeps a bad reference an invalid_request.
        try:
            decode_voice_clone_audio(reference_audio_bytes)
        except ValueError as exc:
            raise ProtocolError(
                "invalid_request", str(exc), f"session.sglang.{reference_field}"
            ) from exc
    session_parameters: dict[str, JsonValue | bytes] = {
        "mode": pipeline_config.default_mode,
        "prompt_language": pipeline_config.default_prompt_language,
        "instructions": session_config.get("instructions"),
        "voice": "clone" if reference_audio_bytes is not None else selected_voice,
        "reference_audio": reference_audio_bytes,
        "decode": pipeline_config.decode.model_dump(mode="json", exclude_none=True),
        "idle_pause": pipeline_config.idle_pause,
    }
    return OmniRequest(inputs=None, params=session_parameters)


class SpeechPublisher(Protocol):
    async def __call__(self, output: OutputChunk) -> None: ...


class SpeechRelayClient(Client):
    """Publish speech outputs as they arrive; they follow their frame's input_done."""

    def __init__(self, client: Client, publish_speech: SpeechPublisher) -> None:
        super().__init__(
            client.coordinator, client.result_builder, client.stream_builder
        )
        self.publish_speech: SpeechPublisher = publish_speech

    async def session_outputs(
        self, session_identity: SessionIdentity
    ) -> AsyncIterator[OutputChunk]:
        async for output_chunk in super().session_outputs(session_identity):
            if (
                output_chunk.kind == "data"
                and output_chunk.format == AMPHIONLIVE_OUTPUT_FORMAT
            ):
                await self.publish_speech(output_chunk)
            else:
                yield output_chunk


class AmphionLiveRealtimeAdapter(CoordinatorAdapter):
    """Interleave audio and tool results in one contiguous pipeline sequence."""

    output_converter: AmphionLiveOutputConverter

    def __init__(
        self,
        client: Client,
        pipeline_config: AmphionLivePipelineConfig,
        limits: SessionLimits,
    ) -> None:
        super().__init__(
            SpeechRelayClient(client, self.publish_speech),
            request_builder=lambda session_config: build_session_request(
                pipeline_config, session_config
            ),
            output_converter=AmphionLiveOutputConverter(),
            input_sample_rate_hz=INPUT_SAMPLE_RATE_HZ,
            atomic_consumption=True,
            stream_eos_outputs=True,
            limits=limits,
        )
        self.input_lock: asyncio.Lock = asyncio.Lock()
        self.next_input_sequence: int = 0
        self.delivery_units: deque[Unit] = deque()
        self.audio_end_ms: float = 0.0
        self.input_ended: bool = False

    async def publish_speech(self, output: OutputChunk) -> None:
        assert self.output_sink is not None
        # note (bianyutong): Late speech can arrive after input_done clears active_unit.
        while (
            self.delivery_units
            and self.delivery_units[0].pipeline_sequence < output.input_seq
        ):
            self.delivery_units.popleft()
        unit = self.delivery_units[0] if self.delivery_units else None
        if unit is not None and unit.pipeline_sequence != output.input_seq:
            unit = None
        else:
            pass
        for event in self.output_converter(output):
            await self.output_sink(event, unit)

    async def process(self, unit: Unit) -> int:
        async with self.input_lock:
            unit = replace(unit, input_sequence=self.next_input_sequence)
            self.delivery_units.append(replace(unit, pcm=b"", images=()))
            consumed = await super().process(unit)
            self.next_input_sequence += 1
            self.audio_end_ms = samples_to_ms(
                unit.start_sample + consumed, INPUT_SAMPLE_RATE_HZ
            )
            self.input_ended = unit.eos
            return consumed

    async def insert_message(self, message: InsertPayload) -> None:
        """Insert a text message that the next audio unit carries into the Thinker."""
        await self.process_chunk(
            TimedChunk(
                modality="text",
                t_start_ms=self.audio_end_ms,
                duration_ms=0.0,
                seq=self.next_input_sequence,
                payload=message,
                format=AMPHIONLIVE_INSERT_FORMAT,
            ),
        )
        self.next_input_sequence += 1

    async def answer_call(self, call_id: str, output: str) -> None:
        assert self.session_identity is not None
        async with self.input_lock:
            if self.input_ended:
                raise ProtocolError("invalid_request", "session input has ended")
            elif call_id not in self.output_converter.unanswered_call_ids:
                raise ProtocolError(
                    "invalid_request",
                    "call_id names no function call awaiting output",
                    "item.call_id",
                )
            elif not output.strip():
                raise ProtocolError(
                    "invalid_request", "function call output is blank", "item.output"
                )
            elif len(output) > MAX_CALL_OUTPUT_CHARACTERS:
                raise ProtocolError(
                    "invalid_request",
                    f"function call output exceeds {MAX_CALL_OUTPUT_CHARACTERS} characters",
                    "item.output",
                )
            else:
                self.output_converter.tool_output_rejected = False
                await self.insert_message(
                    {"role": "tool", "text": output, "spoken": None}
                )
                if self.output_converter.tool_output_rejected:
                    raise ProtocolError(
                        "invalid_request",
                        "function call output exceeds remaining context",
                        "item.output",
                    )
                else:
                    self.output_converter.unanswered_call_ids.remove(call_id)


async def warm_up(
    client: Client,
    pipeline_config: AmphionLivePipelineConfig,
    session_limits: SessionLimits,
    timeout_seconds: float,
) -> None:
    """Open and step 1 to max_sessions silent sessions together, and extend the 9B Thinker by every barge-in replay width, before admission."""

    async def discard_output(event: OutputEvent, unit: Unit | None = None) -> None:
        if isinstance(event, TurnFailure):
            raise RuntimeError(event.message)
        else:
            pass

    # note (bianyutong): A bundle may package no voice, so every warmup session clones two seconds of a full-band tone.
    reference = io.BytesIO()
    with wave.open(reference, "wb") as reference_wav:
        reference_wav.setnchannels(1)
        reference_wav.setsampwidth(PCM16_BYTES_PER_SAMPLE)
        reference_wav.setframerate(INPUT_SAMPLE_RATE_HZ)
        reference_wav.writeframes(b"\x00\x40\x00\xc0" * INPUT_SAMPLE_RATE_HZ)
    session: SessionConfiguration = {
        "audio": {
            "input": {"format": {"type": "audio/pcm", "rate": INPUT_SAMPLE_RATE_HZ}}
        },
        "sglang": {
            "reference_audio": AudioReference(
                media_type="audio/wav",
                data=base64.b64encode(reference.getvalue()).decode(),
            )
        },
    }
    limits = replace(session_limits, operation_timeout_s=timeout_seconds)
    pcm = bytes(FRAME_SAMPLES * PCM16_BYTES_PER_SAMPLE)
    is_hybrid_backbone = AmphionLiveSpec.from_model_dir(
        pipeline_config.model_path
    ).is_hybrid_backbone

    async def step_unit(adapter: AmphionLiveRealtimeAdapter, unit_index: int) -> None:
        await adapter.process(
            Unit(
                index=unit_index,
                start_sample=unit_index * FRAME_SAMPLES,
                pcm=pcm,
                real_samples=FRAME_SAMPLES,
            )
        )

    for batch_size in range(1, pipeline_config.max_sessions + 1):
        adapters = [
            AmphionLiveRealtimeAdapter(client, pipeline_config, limits)
            for _ in range(batch_size)
        ]
        try:
            await asyncio.gather(
                *(
                    adapter.open(
                        f"amphionlive-warmup-{batch_size}-{index}",
                        session,
                        discard_output,
                    )
                    for index, adapter in enumerate(adapters)
                )
            )
            for unit_index in range(WARMUP_UNITS_PER_SESSION):
                await asyncio.gather(
                    *(step_unit(adapter, unit_index) for adapter in adapters)
                )
            if batch_size == 1 and is_hybrid_backbone:
                # note (bianyutong): The 9B Thinker pays a cold cost the first time it extends by a new number of positions; growing user inserts reach every barge-in replay width that silence cannot.
                for word_count in range(1, DEFAULT_REPLAY_MAX_FRAMES):
                    await adapters[0].insert_message(
                        {"role": "user", "text": " a" * word_count, "spoken": None}
                    )
                    await step_unit(
                        adapters[0], WARMUP_UNITS_PER_SESSION + word_count - 1
                    )
            else:
                pass
        finally:
            for adapter in adapters:
                await adapter.close()


def create_realtime_deployment(
    client: Client, pipeline_config: AmphionLivePipelineConfig
) -> RealtimeDeployment:
    """Build the native 80 ms full-duplex RealtimeDeployment for AmphionLive-1.0."""
    session_limits = SessionLimits(
        max_output_chunks=AMPHIONLIVE_MAX_OUTPUT_CHUNKS,
        max_output_bytes=AMPHIONLIVE_MAX_OUTPUT_BYTES,
    )
    spec = AmphionLiveSpec.from_model_dir(pipeline_config.model_path)
    contract = FrontendContract.from_file(
        spec.frontend_contract_path, expected_sha256=spec.frontend_contract_sha256
    )

    def create_adapter() -> AmphionLiveRealtimeAdapter:
        return AmphionLiveRealtimeAdapter(client, pipeline_config, session_limits)

    return RealtimeDeployment(
        capabilities=Capabilities(
            interaction="native",
            input_sample_rate_hz=INPUT_SAMPLE_RATE_HZ,
            output_sample_rate_hz=OUTPUT_SAMPLE_RATE_HZ,
            output_modalities=("audio", "text"),
            native_unit_ms=FRAME_DURATION_MS,
            tail_policy="pad",
            separate_audio_eos=True,
            ordered_tool_inputs=True,
            supports_reference_audio=True,
            voices=discover_packaged_voices(pipeline_config.model_path),
            function_names=tuple(schema.name for schema in contract.tool_schemas),
        ),
        adapter_factory=create_adapter,
        limits=runtime_limits_for_pipeline(
            pipeline_config,
            RuntimeLimits(cleanup_timeout_s=session_limits.operation_timeout_s),
        ),
        session_limits=session_limits,
        max_connections=pipeline_config.max_sessions,
        warmup=partial(warm_up, client, pipeline_config, session_limits),
    )


__all__ = [
    "AmphionLiveRealtimeAdapter",
    "build_session_request",
    "create_realtime_deployment",
    "discover_packaged_voices",
]
