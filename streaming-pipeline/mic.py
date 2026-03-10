import argparse
import asyncio
import contextlib
import json
import logging
import signal
from typing import Optional

import websockets


LOG = logging.getLogger("streaming_pipeline.mic")


def _normalize_device_arg(device: Optional[str]):
    if device is None:
        return None
    d = str(device).strip()
    if d.isdigit():
        return int(d)
    return d


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stream microphone audio to /asr websocket")
    parser.add_argument("--ws-url", default="ws://127.0.0.1:8080/asr")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--channels", type=int, default=1)
    parser.add_argument(
        "--device",
        default=None,
        help="Input device id or exact device name (default: system input device)",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available audio devices and exit",
    )
    parser.add_argument("--block-ms", type=int, default=20, help="Audio callback block size in milliseconds")
    parser.add_argument(
        "--drain-seconds",
        type=float,
        default=8.0,
        help="Time to wait for final transcript updates after stopping capture",
    )
    parser.add_argument("--send-reset", action="store_true", help='Send {"type":"reset"} before streaming')
    parser.add_argument("--log-level", default="info")
    return parser.parse_args()


def _extract_text(msg: dict) -> str:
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
        return f"{committed} | {buffer_text}"
    if committed:
        return committed
    return buffer_text


async def receiver_task(ws, ready_event: asyncio.Event) -> None:
    last = ""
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
            if not use_audio_worklet:
                print(
                    "WARNING: WhisperLiveKit is not in PCM mode. "
                    "Start WLK with --pcm-input for this mic client."
                )
            continue
        if msg_type in {"error", "reset_ok"}:
            print(msg)
            continue
        if msg_type == "ready_to_stop":
            print(msg)
            ready_event.set()
            continue

        try:
            text = _extract_text(msg)
            if text and text != last:
                print(text, flush=True)
                last = text
        except Exception:
            LOG.exception("failed to parse transcript message: %s", msg)


async def sender_task(ws, queue: "asyncio.Queue[Optional[bytes]]") -> None:
    while True:
        chunk = await queue.get()
        if chunk is None:
            return
        await ws.send(chunk)


async def run() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        import sounddevice as sd
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: sounddevice. Install with: pip install sounddevice"
        ) from exc

    if args.list_devices:
        devices = sd.query_devices()
        default_in = sd.default.device[0] if sd.default.device else None
        for idx, dev in enumerate(devices):
            if dev.get("max_input_channels", 0) <= 0:
                continue
            marker = " (default)" if default_in == idx else ""
            print(
                f"[{idx}] {dev['name']}{marker} | in={dev['max_input_channels']} "
                f"| sr={int(dev.get('default_samplerate', 0))}"
            )
        return

    device = _normalize_device_arg(args.device)

    blocksize = max(1, int(args.sample_rate * args.block_ms / 1000))
    queue: "asyncio.Queue[Optional[bytes]]" = asyncio.Queue(maxsize=256)
    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()
    ready_event = asyncio.Event()
    dropped = 0

    def _enqueue(payload: bytes) -> None:
        nonlocal dropped
        try:
            queue.put_nowait(payload)
        except asyncio.QueueFull:
            dropped += 1

    def audio_callback(indata, frames, time_info, status):  # noqa: ARG001
        if status:
            LOG.warning("Audio callback status: %s", status)
        payload = indata.tobytes()
        loop.call_soon_threadsafe(_enqueue, payload)

    async with websockets.connect(args.ws_url, max_size=None) as ws:
        if args.send_reset:
            await ws.send(json.dumps({"type": "reset"}))
        await ws.send(
            json.dumps(
                {
                    "type": "audio_config",
                    "sample_rate": args.sample_rate,
                    "channels": args.channels,
                    "sample_width": 2,
                }
            )
        )

        recv = asyncio.create_task(receiver_task(ws, ready_event))
        send = asyncio.create_task(sender_task(ws, queue))

        def on_signal() -> None:
            stop_event.set()

        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(Exception):
                loop.add_signal_handler(sig, on_signal)

        with sd.InputStream(
            samplerate=args.sample_rate,
            channels=args.channels,
            dtype="int16",
            blocksize=blocksize,
            device=device,
            callback=audio_callback,
        ):
            print(
                f"Streaming mic to {args.ws_url} "
                f"({args.sample_rate} Hz, {args.channels} ch, {args.block_ms} ms blocks, device={device}). Ctrl+C to stop."
            )
            await stop_event.wait()

        await queue.put(None)
        await send

        await ws.send(json.dumps({"type": "end_of_stream"}))
        await ready_event.wait()

        recv.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await recv

    if dropped:
        LOG.warning("Dropped %d audio chunks due to backpressure", dropped)


if __name__ == "__main__":
    asyncio.run(run())
