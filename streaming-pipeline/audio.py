import argparse
import asyncio
import contextlib
import json
import logging
import time
import wave
from pathlib import Path
from typing import Any, Optional, Tuple, Union

import websockets


LOG = logging.getLogger("streaming_pipeline.audio")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stream a WAV file to /asr in 10ms chunks")
    parser.add_argument("--filename", default="samples/teo.wav", help="Path to a .wav file")
    parser.add_argument("--ws-url", default="ws://127.0.0.1:8080/asr")
    parser.add_argument("--chunk-ms", type=int, default=10, help="Chunk size in milliseconds")
    parser.add_argument("--no-realtime", action="store_true", help="Send chunks without wall-clock pacing")
    parser.add_argument("--drain-seconds", type=float, default=8.0, help="Time to wait for final transcript updates")
    parser.add_argument("--send-reset", action="store_true", help='Send {"type":"reset"} before streaming')
    parser.add_argument("--log-level", default="info")
    return parser.parse_args()


def _extract_text(msg: dict, *, text_separator: str = " | ") -> str:
    lines = msg.get("lines", []) or []
    parts = []
    for seg in lines:
        text = seg.get("text", "")
        if not isinstance(text, str):
            continue
        text = text.strip()
        if text:
            parts.append(text)
    committed = " ".join(parts).strip()
    buffer_text = msg.get("buffer_transcription", "")
    if not isinstance(buffer_text, str):
        buffer_text = ""
    buffer_text = buffer_text.strip()
    if committed and buffer_text:
        return f"{committed}{text_separator}{buffer_text}"
    if committed:
        return committed
    return buffer_text


def load_wav_raw(path: Path) -> Tuple[bytes, int, int, int]:
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        rate = wf.getframerate()
        sample_width = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    return raw, rate, channels, sample_width


async def receiver_task(
    ws,
    ready_event: asyncio.Event,
    *,
    print_updates: bool = True,
    text_separator: str = " | ",
    transcript_state: Optional[dict[str, Any]] = None,
    error_messages: Optional[list[dict[str, Any]]] = None,
) -> None:
    """Receive transcript/control messages and track the latest hypothesis."""
    last = ""
    if transcript_state is not None:
        last = str(transcript_state.get("last", ""))

    async for raw in ws:
        if isinstance(raw, bytes):
            continue
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            continue

        msg_type = msg.get("type")
        if msg_type == "audio_config_ok":
            LOG.info(
                "server audio config accepted: %s Hz, %s ch, %s bytes/sample -> %s Hz",
                msg.get("sample_rate"),
                msg.get("channels"),
                msg.get("sample_width"),
                msg.get("target_rate"),
            )
            continue
        if msg_type == "config":
            use_audio_worklet = bool(msg.get("useAudioWorklet"))
            if not use_audio_worklet and print_updates:
                print(
                    "WARNING: WhisperLiveKit is not in PCM mode. "
                    "Start WLK with --pcm-input for this audio client."
                )
            continue
        if msg_type in {"error", "reset_ok", "end_of_stream_ok"}:
            if error_messages is not None and msg_type == "error":
                error_messages.append(msg)
            if print_updates:
                print(msg)
            continue
        if msg_type == "ready_to_stop":
            if print_updates:
                print(msg)
            ready_event.set()
            continue

        try:
            text = _extract_text(msg, text_separator=text_separator)
            if text and text != last:
                if print_updates:
                    print(text, flush=True)
                last = text
                if transcript_state is not None:
                    transcript_state["last"] = text
                    transcript_state["updates"] = int(transcript_state.get("updates", 0)) + 1
        except Exception:
            LOG.exception("failed to parse transcript message: %s", msg)


async def stream_wav_file(
    wav_path: Union[str, Path],
    ws_url: str,
    *,
    chunk_ms: int = 10,
    realtime: bool = True,
    drain_seconds: float = 8.0,
    send_reset: bool = False,
    print_updates: bool = True,
    text_separator: str = " | ",
) -> dict[str, Any]:
    """Stream one WAV file and return runtime stats plus final hypothesis."""
    path = Path(wav_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if path.suffix.lower() != ".wav":
        raise ValueError("Only .wav files are supported")

    pcm_bytes, sample_rate, channels, sample_width = load_wav_raw(path)
    bytes_per_chunk = int(sample_rate * chunk_ms / 1000) * channels * sample_width
    if sample_width not in (1, 2, 3, 4):
        raise ValueError(f"Unsupported WAV sample width: {sample_width}")
    if bytes_per_chunk <= 0:
        raise ValueError("--chunk-ms results in empty chunk size")

    total_chunks = (len(pcm_bytes) + bytes_per_chunk - 1) // bytes_per_chunk
    LOG.info(
        "Streaming %s: %d bytes, %d Hz, %d ch, %d-byte samples, %dms chunks (%d chunks)",
        path.name,
        len(pcm_bytes),
        sample_rate,
        channels,
        sample_width,
        chunk_ms,
        total_chunks,
    )

    ready_event = asyncio.Event()
    transcript_state: dict[str, Any] = {"last": "", "updates": 0}
    error_messages: list[dict[str, Any]] = []
    started = time.perf_counter()

    async with websockets.connect(ws_url, max_size=None) as ws:
        recv = asyncio.create_task(
            receiver_task(
                ws,
                ready_event,
                print_updates=print_updates,
                text_separator=text_separator,
                transcript_state=transcript_state,
                error_messages=error_messages,
            )
        )
        try:
            if send_reset:
                await ws.send(json.dumps({"type": "reset"}))
            await ws.send(
                json.dumps(
                    {
                        "type": "audio_config",
                        "sample_rate": sample_rate,
                        "channels": channels,
                        "sample_width": sample_width,
                    }
                )
            )

            for off in range(0, len(pcm_bytes), bytes_per_chunk):
                chunk = pcm_bytes[off : off + bytes_per_chunk]
                await ws.send(chunk)
                if realtime:
                    await asyncio.sleep(chunk_ms / 1000.0)

            await ws.send(json.dumps({"type": "end_of_stream"}))
            await ready_event.wait()
        finally:
            recv.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await recv

    return {
        "sample": path.name,
        "chunks_sent": total_chunks,
        "bytes_sent": len(pcm_bytes),
        "sample_rate": sample_rate,
        "channels": channels,
        "sample_width": sample_width,
        "chunk_ms": int(chunk_ms),
        "realtime": bool(realtime),
        "drain_seconds": float(drain_seconds),
        "transcript_updates": int(transcript_state.get("updates", 0)),
        "hypothesis": str(transcript_state.get("last", "")),
        "errors": error_messages,
        "elapsed_s": round(time.perf_counter() - started, 3),
    }


async def run() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        await stream_wav_file(
            args.filename,
            args.ws_url,
            chunk_ms=args.chunk_ms,
            realtime=not args.no_realtime,
            drain_seconds=args.drain_seconds,
            send_reset=args.send_reset,
            print_updates=True,
            text_separator=" | ",
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    asyncio.run(run())
