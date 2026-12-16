# SPDX-License-Identifier: Apache-2.0
"""Serve AmphionLive-1.0 9B from the HF cache and stream it over /v1/realtime."""

import asyncio
import base64
import json
import sys
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import soundfile
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from websockets.asyncio.client import ClientConnection, connect

from scripts.export_amphionlive import export_hf_bundle
from sglang_omni.models.amphionlive.frame_payloads import (
    FRAME_DURATION_MS,
    FRAME_SAMPLES,
    INPUT_SAMPLE_RATE_HZ,
    OUTPUT_SAMPLE_RATE_HZ,
    PCM16_AMPLITUDE_SCALE,
    PCM16_BYTES_PER_SAMPLE,
)
from sglang_omni.utils import find_available_port
from tests.utils import REPO_ROOT, server_log_file, start_server_from_cmd, stop_server

THINKER_REPO = "AmphionLive/AmphionLive-1.0-9B"
TALKER_REPO = "AmphionLive/AmphionLive-1.0-Talker"
ENCODER_REPO = "nvidia/nemotron-3.5-asr-streaming-0.6b"
SERVER_CONFIG = REPO_ROOT / "examples/configs/amphionlive_9b.yaml"
QUESTION_WAV = (
    REPO_ROOT / "benchmarks/duplex/assets/minicpmo_baseline_clips/capital_question.wav"
)
REFERENCE_WAV = REPO_ROOT / "docs/_static/audio/ref_voice.wav"
FRAME_BYTES = FRAME_SAMPLES * PCM16_BYTES_PER_SAMPLE
SPEECH_FRAMES = 136
SILENCE_FRAMES = 25
EVENT_TIMEOUT_S = 60
HTTP_TIMEOUT_S = 10


def cached_snapshot_dir(repo_id: str) -> Path:
    try:
        return Path(snapshot_download(repo_id, local_files_only=True))
    except LocalEntryNotFoundError:
        pytest.skip(f"{repo_id} is not in the local HF cache")


@pytest.fixture(scope="module")
def amphionlive_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    thinker_dir = cached_snapshot_dir(THINKER_REPO)
    talker_dir = cached_snapshot_dir(TALKER_REPO)
    encoder_dir = cached_snapshot_dir(ENCODER_REPO)
    bundle_dir = export_hf_bundle(
        str(thinker_dir),
        tmp_path_factory.mktemp("amphionlive") / "bundle",
        talker_source=str(talker_dir),
        encoder_source=str(encoder_dir),
    )
    port = find_available_port()
    process = start_server_from_cmd(
        [
            sys.executable,
            "-m",
            "sglang_omni.cli",
            "serve",
            "--config",
            str(SERVER_CONFIG),
            "--model-path",
            str(bundle_dir),
            "--enable-realtime",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        server_log_file(tmp_path_factory, "amphionlive_realtime"),
        port,
    )
    try:
        yield f"127.0.0.1:{port}"
    finally:
        stop_server(process)


def fetch_json(url: str) -> dict[str, object]:
    with urllib.request.urlopen(url, timeout=HTTP_TIMEOUT_S) as response:
        return json.loads(response.read())


def load_pcm16_16khz(wav_path: Path) -> bytes:
    waveform, sample_rate_hz = soundfile.read(str(wav_path), dtype="float32")
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1)
    else:
        pass
    if sample_rate_hz != INPUT_SAMPLE_RATE_HZ:
        target_length = int(
            round(len(waveform) * INPUT_SAMPLE_RATE_HZ / sample_rate_hz)
        )
        source_positions = np.linspace(0.0, 1.0, len(waveform), endpoint=False)
        target_positions = np.linspace(0.0, 1.0, target_length, endpoint=False)
        waveform = np.interp(target_positions, source_positions, waveform)
    else:
        pass
    clipped = np.clip(waveform, -1.0, 1.0)
    return np.round(clipped * (PCM16_AMPLITUDE_SCALE - 1.0)).astype("<i2").tobytes()


async def read_through(
    websocket: ClientConnection, final_type: str
) -> list[dict[str, object]]:
    events = []
    async with asyncio.timeout(EVENT_TIMEOUT_S):
        while True:
            event = json.loads(await websocket.recv())
            events.append(event)
            if event["type"] == final_type:
                return events
            else:
                assert event["type"] not in ("error", "session.closed"), event


@pytest.mark.accelerator
@pytest.mark.benchmark
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "speech", [True, False], ids=["speech-whole", "silence-partial"]
)
async def test_live_pipeline_realtime_stream(
    amphionlive_server: str, speech: bool
) -> None:
    """Every input unit gets one receipt in order, and a spoken question gets a spoken reply."""
    capabilities = await asyncio.to_thread(
        fetch_json, f"http://{amphionlive_server}/v1/realtime/capabilities"
    )
    assert capabilities["native_full_duplex"] is True
    assert capabilities["native_unit_ms"] == FRAME_DURATION_MS
    assert capabilities["output_audio_format"]["rate"] == OUTPUT_SAMPLE_RATE_HZ

    if speech:
        input_pcm = load_pcm16_16khz(QUESTION_WAV)[: SPEECH_FRAMES * FRAME_BYTES]
        input_pcm = input_pcm.ljust(SPEECH_FRAMES * FRAME_BYTES, b"\x00")
    else:
        input_pcm = bytes(SILENCE_FRAMES * FRAME_BYTES + FRAME_BYTES // 2)
    total_frames = -(-len(input_pcm) // FRAME_BYTES)

    async with connect(
        f"ws://{amphionlive_server}/v1/realtime", proxy=None, max_size=2**23
    ) as websocket:
        await read_through(websocket, "session.created")
        await websocket.send(
            json.dumps(
                {
                    "type": "session.update",
                    "event_id": "configure",
                    "session": {
                        "output_modalities": ["audio"],
                        "sglang": {
                            "reference_audio": {
                                "media_type": "audio/wav",
                                "data": base64.b64encode(
                                    REFERENCE_WAV.read_bytes()
                                ).decode(),
                            }
                        },
                    },
                }
            )
        )
        await read_through(websocket, "session.updated")
        events = []
        for frame_index in range(total_frames):
            frame_pcm = input_pcm[
                frame_index * FRAME_BYTES : (frame_index + 1) * FRAME_BYTES
            ]
            await websocket.send(
                json.dumps(
                    {
                        "type": "input_audio_buffer.append",
                        "event_id": f"append-{frame_index}",
                        "audio": base64.b64encode(frame_pcm).decode(),
                        "sglang": {
                            "seq": frame_index,
                            "t_start_ms": float(frame_index * FRAME_DURATION_MS),
                        },
                    }
                )
            )
            if len(frame_pcm) == FRAME_BYTES:
                events.extend(await read_through(websocket, "sglang.unit.done"))
            else:
                pass
        await websocket.send(
            json.dumps({"type": "sglang.input_audio.end", "event_id": "end"})
        )
        events.extend(await read_through(websocket, "sglang.input_audio.drained"))
        await websocket.send(json.dumps({"type": "session.close", "event_id": "close"}))
        events.extend(await read_through(websocket, "session.closed"))

    assert [
        event["unit_id"] for event in events if event["type"] == "sglang.unit.done"
    ] == [f"unit_{index}" for index in range(total_frames)]
    for event in events:
        if event["type"] == "response.done":
            response_body = event["response"]
            assert (
                response_body["status"],
                response_body["status_details"]["reason"],
            ) in (
                ("incomplete", "max_output_tokens"),
                ("completed", "stop"),
                ("completed", "tool_call"),
            ), response_body
        else:
            pass
    if speech:
        transcript = "".join(
            event["delta"]
            for event in events
            if event["type"] == "response.output_audio_transcript.delta"
        )
        audio = b"".join(
            base64.b64decode(event["delta"])
            for event in events
            if event["type"] == "response.output_audio.delta"
        )
        assert transcript.strip()
        assert audio
    else:
        pass
