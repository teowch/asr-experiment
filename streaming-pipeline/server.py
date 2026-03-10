import argparse
import asyncio
import contextlib
import json
import logging
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import numpy as np
import soxr
import uvicorn
import websockets

from webrtc_audio_processing import AudioProcessingModule as WebRTCAPM


logger = logging.getLogger("streaming_pipeline.server")
TARGET_SAMPLE_RATE = 16000


class AudioTransform:
    """Convert incoming PCM to mono s16le at out_rate before forwarding (optionally through WebRTC APM)."""

    def __init__(
        self,
        out_rate: int = TARGET_SAMPLE_RATE,
        *,
        enable_apm: bool = True,
        # Tuning knobs (sane defaults for ASR pipelines)
        ns_level: int = 2,   # 0..3
        vad_level: int = 2,  # 0..3 (only if enable_vad=True in wrapper)
    ) -> None:
        self.out_rate = int(out_rate)

        # Input stream format (set by configure)
        self.sample_rate = TARGET_SAMPLE_RATE
        self.channels = 1
        self.sample_width = 2

        # Resample/align
        self._byte_remainder = b""
        self._resampler: Optional[soxr.ResampleStream] = None

        # --- APM state ---
        self._enable_apm = bool(enable_apm)
        self._ns_level = int(ns_level)
        self._vad_level = int(vad_level)

        self._apm = None
        self._apm_inbuf = bytearray()  # buffer of TARGET-format bytes (mono s16le at out_rate)
        self._apm_frame_bytes = int(self.out_rate * 0.01) * 2  # 10ms * 2 bytes/sample (mono s16le)

        self._init_apm()

    def _init_apm(self) -> None:
        """Initialize WebRTC APM once and keep it for the lifetime of the stream."""
        self._apm = None
        if not self._enable_apm:
            return
        if WebRTCAPM is None:
            # APM wrapper not installed; fall back to no-op
            return

        # Typical wrapper supports NS + VAD; AGC/HPF depend on wrapper/library.
        apm = WebRTCAPM(enable_ns=True, enable_vad=True)
        apm.set_stream_format(self.out_rate, 1)     # out_rate, mono :contentReference[oaicite:3]{index=3}
        apm.set_ns_level(max(0, min(3, self._ns_level)))    # 0..3 :contentReference[oaicite:4]{index=4}
        apm.set_vad_level(max(0, min(3, self._vad_level)))  # 0..3 :contentReference[oaicite:5]{index=5}
        self._apm = apm

    def configure(self, sample_rate: int, channels: int, sample_width: int) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be > 0")
        if channels <= 0:
            raise ValueError("channels must be > 0")
        if sample_width not in (1, 2, 3, 4):
            raise ValueError("sample_width must be one of: 1, 2, 3, 4")

        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        self.sample_width = int(sample_width)
        self.reset_state()

    def reset_state(self) -> None:
        self._byte_remainder = b""
        if self._resampler is not None:
            self._resampler.clear()
            self._resampler = None

        # Reset APM buffers (keeps APM instance, but you can also re-init to reset its internal state)
        self._apm_inbuf.clear()
        # If you prefer a hard reset of APM internal state per stream:
        # self._init_apm()

    def _decode_pcm(self, raw: bytes) -> np.ndarray:
        sw = self.sample_width
        if sw == 1:
            u8 = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
            return (u8 - 128.0) / 128.0
        if sw == 2:
            i16 = np.frombuffer(raw, dtype="<i2").astype(np.float32)
            return i16 / 32768.0
        if sw == 3:
            b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
            i32 = (
                b[:, 0].astype(np.int32)
                | (b[:, 1].astype(np.int32) << 8)
                | (b[:, 2].astype(np.int32) << 16)
            )
            sign = i32 & 0x800000
            i32 = i32 - (sign << 1)
            return i32.astype(np.float32) / 8388608.0
        i32 = np.frombuffer(raw, dtype="<i4").astype(np.float32)
        return i32 / 2147483648.0

    def _resample_stream(self, mono: np.ndarray, *, last: bool = False) -> np.ndarray:
        if self.sample_rate == self.out_rate:
            return mono

        if self._resampler is None:
            self._resampler = soxr.ResampleStream(
                in_rate=float(self.sample_rate),
                out_rate=float(self.out_rate),
                num_channels=1,
                dtype="float32",
                quality="HQ",
            )

        if mono.size == 0 and not last:
            return np.zeros(0, dtype=np.float32)

        out = self._resampler.resample_chunk(
            mono.astype(np.float32, copy=False),
            last=last,
        )
        if out.size == 0:
            return np.zeros(0, dtype=np.float32)
        return out.astype(np.float32, copy=False)

    @staticmethod
    def _encode_s16(pcm: np.ndarray) -> bytes:
        if pcm.size == 0:
            return b""
        return (pcm * 32768.0).clip(-32768, 32767).astype("<i2").tobytes()

    # ---------------- APM FILTER ----------------

    def apm_filter(self, data_s16le_mono: bytes) -> bytes:
        """
        Apply WebRTC APM to TARGET-format bytes (mono s16le at out_rate).
        Important: most wrappers require exactly 10ms per call. :contentReference[oaicite:6]{index=6}
        """
        if not data_s16le_mono:
            return b""

        # If APM isn't available, no-op
        if self._apm is None:
            return data_s16le_mono

        self._apm_inbuf.extend(data_s16le_mono)
        out = bytearray()

        # Process in 10ms frames
        while len(self._apm_inbuf) >= self._apm_frame_bytes:
            frame = bytes(self._apm_inbuf[: self._apm_frame_bytes])
            del self._apm_inbuf[: self._apm_frame_bytes]

            processed = self._apm.process_stream(frame)  # 10ms frame in, 10ms frame out :contentReference[oaicite:7]{index=7}
            out.extend(processed)

        return bytes(out)

    # ---------------- MAIN PROCESS ----------------

    def process(self, chunk: bytes) -> bytes:
        if not chunk:
            return b""

        # Align to whole input samples (avoid cutting in middle of a sample)
        frame_size = self.sample_width * self.channels
        data = self._byte_remainder + chunk
        aligned = (len(data) // frame_size) * frame_size
        if aligned == 0:
            self._byte_remainder = data
            return b""

        payload = data[:aligned]
        self._byte_remainder = data[aligned:]

        # If already in target format, still run APM (if enabled)
        if self.sample_rate == self.out_rate and self.channels == 1 and self.sample_width == 2:
            return self.apm_filter(payload)

        # Decode -> mono float32
        pcm = self._decode_pcm(payload)
        if self.channels > 1:
            pcm = pcm.reshape(-1, self.channels).mean(axis=1).astype(np.float32)

        # Resample -> encode -> APM
        resampled = self._resample_stream(pcm)
        encoded = self._encode_s16(resampled)
        return self.apm_filter(encoded)

    def flush(self) -> bytes:
        """
        Flush pending resampler output and any remaining partial APM frame at end-of-stream.
        Strategy: pad APM remainder with zeros to a full 10ms frame so you don't drop tail audio.
        """
        self._byte_remainder = b""

        # Flush resampler
        resampled = self._resample_stream(np.zeros(0, dtype=np.float32), last=True)
        if self._resampler is not None:
            self._resampler.clear()
        tail = self._encode_s16(resampled)

        out = bytearray()
        out.extend(self.apm_filter(tail))

        # Flush APM remainder (pad to 10ms)
        if self._apm is not None and len(self._apm_inbuf) > 0:
            rem = bytes(self._apm_inbuf)
            self._apm_inbuf.clear()

            # Pad to next full 10ms frame
            pad = (-len(rem)) % self._apm_frame_bytes
            rem_padded = rem + (b"\x00" * pad)

            # Process padded frames and then trim padding back off
            processed = self.apm_filter(rem_padded)
            if pad:
                processed = processed[:-pad]
            out.extend(processed)

        return bytes(out)


class WhisperBridge:
    def __init__(self, wlk_url: str) -> None:
        self.wlk_url = wlk_url
        self._wlk_ws = None
        self._wlk_lock = asyncio.Lock()
        self._client_lock = asyncio.Lock()
        self._active_client: Optional[WebSocket] = None
        self._receiver_task: Optional[asyncio.Task] = None
        self._ready_to_stop_event = asyncio.Event()
        self._forwarded_chunks = 0
        self._forwarded_bytes = 0

    async def ensure_connected(self) -> None:
        async with self._wlk_lock:
            if self._wlk_ws is not None:
                return
            self._wlk_ws = await websockets.connect(self.wlk_url, max_size=None)
            self._ready_to_stop_event.clear()
            logger.info("connected to WhisperLiveKit: %s", self.wlk_url)
            self._receiver_task = asyncio.create_task(self._relay_from_wlk(self._wlk_ws))

    async def _relay_from_wlk(self, ws) -> None:
        try:
            async for msg in ws:
                client = self._active_client
                if client is None:
                    continue
                if isinstance(msg, str):
                    try:
                        payload = json.loads(msg)
                    except json.JSONDecodeError:
                        payload = None
                    if isinstance(payload, dict) and payload.get("type") == "ready_to_stop":
                        self._ready_to_stop_event.set()
                        continue
                    await client.send_text(msg)
                else:
                    await client.send_bytes(msg)
        except Exception:
            logger.exception("upstream receiver failed")
        finally:
            async with self._wlk_lock:
                if self._wlk_ws is ws:
                    self._wlk_ws = None
            with contextlib.suppress(Exception):
                await ws.close()

    async def _drop_upstream(self) -> None:
        ws = self._wlk_ws
        self._wlk_ws = None
        if ws is not None:
            with contextlib.suppress(Exception):
                await ws.close()

    async def close_upstream_session(self) -> None:
        """Close current upstream websocket so WLK resets per-connection state."""
        async with self._wlk_lock:
            ws = self._wlk_ws
            self._wlk_ws = None
            receiver = self._receiver_task
            self._receiver_task = None

        if receiver and not receiver.done():
            receiver.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await receiver

        if ws is not None:
            with contextlib.suppress(Exception):
                await ws.close()

    async def reset_upstream(self) -> None:
        await self.close_upstream_session()
        await self.ensure_connected()

    async def send_audio(self, data: bytes) -> None:
        last_error: Optional[Exception] = None
        for _ in range(2):
            await self.ensure_connected()
            ws = self._wlk_ws
            if ws is None:
                continue
            try:
                await ws.send(data)
                if data:
                    self._forwarded_chunks += 1
                    self._forwarded_bytes += len(data)
                    if logger.isEnabledFor(logging.DEBUG) and self._forwarded_chunks % 50 == 0:
                        logger.debug(
                            "forwarded %d chunks (%d bytes) to upstream",
                            self._forwarded_chunks,
                            self._forwarded_bytes,
                        )
                return
            except Exception as exc:
                last_error = exc
                logger.exception("failed to send audio to upstream; reconnecting")
                async with self._wlk_lock:
                    if self._wlk_ws is ws:
                        self._wlk_ws = None
                with contextlib.suppress(Exception):
                    await ws.close()
        raise RuntimeError(f"could not send audio to upstream websocket: {last_error!r}")

    async def signal_end_of_stream(self) -> None:
        """Forward an empty binary frame so WLK can flush and finalize."""
        self._ready_to_stop_event.clear()
        await self.send_audio(b"")

    async def wait_ready_to_stop(self) -> None:
        await self._ready_to_stop_event.wait()

    async def attach_client(self, client: WebSocket) -> bool:
        if self._client_lock.locked():
            return False
        await self._client_lock.acquire()
        self._active_client = client
        return True

    async def detach_client(self) -> None:
        self._active_client = None
        if self._client_lock.locked():
            self._client_lock.release()

    async def shutdown(self) -> None:
        await self.close_upstream_session()

def create_app(
    wlk_url: str,
    *,
    enable_apm: bool = True,
    ns_level: int = 2,
    vad_level: int = 2,
) -> FastAPI:
    app = FastAPI(title="Streaming Pipeline Bridge")
    bridge = WhisperBridge(wlk_url)

    @app.on_event("shutdown")
    async def _shutdown() -> None:
        await bridge.shutdown()

    @app.websocket("/asr")
    async def asr(websocket: WebSocket) -> None:
        await websocket.accept()
        logger.info("asr connected")
        transform = AudioTransform(
            out_rate=TARGET_SAMPLE_RATE,
            enable_apm=enable_apm,
            ns_level=ns_level,
            vad_level=vad_level,
        )

        try:
            attached = await bridge.attach_client(websocket)
        except Exception:
            logger.exception("failed to attach asr client")
            with contextlib.suppress(Exception):
                await websocket.send_json(
                    {
                        "type": "error",
                        "message": f"failed to initialize ASR bridge (upstream={wlk_url})",
                    }
                )
                await websocket.close(code=1011)
            return

        if not attached:
            await websocket.send_json(
                {"type": "error", "message": "another asr session is already active"}
            )
            await websocket.close(code=1013)
            return

        try:
            try:
                await bridge.ensure_connected()
            except Exception as exc:
                logger.exception("failed to connect to WhisperLiveKit upstream")
                await websocket.send_json(
                    {
                        "type": "error",
                        "message": f"cannot reach WhisperLiveKit upstream at {wlk_url}",
                        "details": str(exc),
                    }
                )
                return

            while True:
                message = await websocket.receive()
                data = message.get("bytes")
                text = message.get("text")

                if data is not None:
                    if data:
                        try:
                            out = transform.process(data)
                            if logger.isEnabledFor(logging.DEBUG):
                                logger.debug(
                                    "received %d bytes from client, produced %d bytes for upstream",
                                    len(data),
                                    len(out),
                                )
                            if out:
                                await bridge.send_audio(out)
                        except Exception as exc:
                            logger.exception("failed to forward audio to upstream")
                            await websocket.send_json(
                                {
                                    "type": "error",
                                    "message": f"cannot reach WhisperLiveKit upstream at {wlk_url}",
                                    "details": str(exc),
                                }
                            )
                            # Keep client connected; next chunk will retry.
                    continue

                if text is not None:
                    try:
                        obj = json.loads(text)
                    except json.JSONDecodeError:
                        obj = {}
                    if obj.get("type") == "audio_config":
                        try:
                            transform.configure(
                                sample_rate=int(obj.get("sample_rate", TARGET_SAMPLE_RATE)),
                                channels=int(obj.get("channels", 1)),
                                sample_width=int(obj.get("sample_width", 2)),
                            )
                            await websocket.send_json(
                                {
                                    "type": "audio_config_ok",
                                    "sample_rate": transform.sample_rate,
                                    "channels": transform.channels,
                                    "sample_width": transform.sample_width,
                                    "target_rate": TARGET_SAMPLE_RATE,
                                }
                            )
                        except Exception as exc:
                            await websocket.send_json(
                                {
                                    "type": "error",
                                    "message": "invalid audio_config",
                                    "details": str(exc),
                                }
                            )
                        continue
                    if obj.get("type") == "reset":
                        try:
                            transform.reset_state()
                            await bridge.reset_upstream()
                            await websocket.send_json({"type": "reset_ok"})
                        except Exception:
                            logger.exception("failed to reset upstream")
                            await websocket.send_json(
                                {
                                    "type": "error",
                                    "message": f"cannot reset WhisperLiveKit upstream at {wlk_url}",
                                }
                            )
                    if obj.get("type") == "end_of_stream":
                        try:
                            pending = transform.flush()
                            if pending:
                                await bridge.send_audio(pending)
                            await bridge.signal_end_of_stream()
                            await websocket.send_json({"type": "end_of_stream_ok"})
                            await bridge.wait_ready_to_stop()
                            await websocket.send_json({"type": "ready_to_stop"})
                        except Exception as exc:
                            logger.exception("failed to signal end_of_stream upstream")
                            await websocket.send_json(
                                {
                                    "type": "error",
                                    "message": "failed to signal end_of_stream upstream",
                                    "details": str(exc),
                                }
                            )
                    continue

                if message.get("type") == "websocket.disconnect":
                    break
        except WebSocketDisconnect:
            logger.info("asr client disconnected")
        except Exception:
            logger.exception("asr bridge failed")
            with contextlib.suppress(Exception):
                await websocket.send_json(
                    {"type": "error", "message": "failed to bridge to WhisperLiveKit"}
                )
        finally:
            await bridge.detach_client()
            # Clear WLK per-session buffers whenever mic/client disconnects.
            await bridge.close_upstream_session()
            with contextlib.suppress(Exception):
                await websocket.close()

    return app


def parse_cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audio bridge to WhisperLiveKit")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--wlk-url", default="ws://127.0.0.1:8675/asr")
    parser.add_argument(
        "--disable-apm",
        action="store_true",
        help="Disable WebRTC APM processing and forward normalized PCM without NS/VAD filtering",
    )
    parser.add_argument(
        "--ns-level",
        type=int,
        default=2,
        choices=[0, 1, 2, 3],
        help="WebRTC APM noise suppression level (0-3, higher is more aggressive)",
    )
    parser.add_argument(
        "--vad-level",
        type=int,
        default=2,
        choices=[0, 1, 2, 3],
        help="WebRTC APM VAD aggressiveness level (0-3, higher is more aggressive)",
    )
    parser.add_argument("--log-level", default="info")
    return parser.parse_args()


def main() -> None:
    args = parse_cli()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    app = create_app(
        args.wlk_url,
        enable_apm=not args.disable_apm,
        ns_level=args.ns_level,
        vad_level=args.vad_level,
    )
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level=args.log_level,
        ws_ping_interval=None,
        ws_ping_timeout=None,
    )


if __name__ == "__main__":
    main()
