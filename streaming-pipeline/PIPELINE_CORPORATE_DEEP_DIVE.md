# ASR Pipeline Deep Dive (Corporate Presentation Version)

Author: Codex analysis from current repository code  
Date: 2026-03-03  
Scope: `streaming-pipeline/*` and `WhisperLiveKit/*` as currently present in this repo

---

## 1. Executive Summary

This project is a real-time ASR system with two main layers:

1. A custom gateway (`streaming-pipeline/server.py`) that accepts client audio, normalizes/transforms it, and forwards it to WhisperLiveKit.
2. WhisperLiveKit (`WhisperLiveKit/whisperlivekit/*`) that performs streaming transcription (and optionally diarization/translation), then returns incremental transcript updates.

At runtime, the effective topology is:

`Audio Client (WAV or mic) -> Gateway (port 8080) -> WhisperLiveKit (port 8675) -> Gateway -> Client`

Important: the current top-level `README.md` describes a larger experiment harness (baseline/sweep/isolate scripts, etc.) that is not present in this checkout. The implemented runtime pipeline is the gateway + client + WhisperLiveKit stack described in this document.

---

## 2. What Exists in Code Today

## 2.1 Core files in `streaming-pipeline`

- `server.py`: FastAPI WebSocket gateway + audio transform layer.
- `audio.py`: WAV streaming client (realtime or faster-than-realtime mode).
- `mic.py`: live microphone streaming client.
- `wlk-up.sh`: shell helper to run/start a WhisperLiveKit Docker container.
- `run.py`: currently a placeholder (not a full orchestrator).

## 2.2 Core files in `WhisperLiveKit`

- `whisperlivekit/basic_server.py`: WebSocket ASR server endpoint.
- `whisperlivekit/audio_processor.py`: central streaming processing pipeline.
- `whisperlivekit/core.py`: model/backend policy construction.
- `whisperlivekit/config.py`: runtime defaults and typed config.
- `whisperlivekit/tokens_alignment.py`: conversion of token streams into frontend-ready transcript lines.
- `whisperlivekit/silero_vad_iterator.py`: VAC/VAD iterator used for speech/silence segmentation.

---

## 3. End-to-End Architecture

```text
+-------------------+         +--------------------------------+         +-------------------------------------+
| Client            |  WS     | Gateway (streaming-pipeline)   |  WS     | WhisperLiveKit                     |
| - audio.py (WAV)  | <-----> | - /asr endpoint                | <-----> | - /asr endpoint                    |
| - mic.py (live)   |         | - AudioTransform               |         | - AudioProcessor                   |
|                   |         |   decode/downmix/resample/APM  |         | - VAC + streaming ASR policy       |
+-------------------+         +--------------------------------+         +-------------------------------------+
          ^                                                                                 |
          |-------------------------------- transcript JSON updates -------------------------|
```

Data-plane and control-plane share the same websocket:

- Binary frames: audio payload.
- JSON text frames: control (`audio_config`, `reset`, `end_of_stream`) and status responses.

---

## 4. Runtime Sequence (Detailed)

## 4.1 Startup

1. Start WhisperLiveKit (typically with `--pcm-input`) on `:8675`.
2. Start gateway (`server.py`) on `:8080` with upstream URL `ws://127.0.0.1:8675/asr`.
3. Start client (`audio.py` or `mic.py`) targeting gateway `ws://127.0.0.1:8080/asr`.

## 4.2 Session establishment

1. Client websocket connects to gateway `/asr`.
2. Gateway opens/ensures one upstream websocket to WhisperLiveKit.
3. Gateway binds this client as the active session.
4. Client sends JSON `audio_config` (sample rate, channels, sample width).
5. Gateway validates and applies transform config; replies `audio_config_ok`.

## 4.3 Streaming loop

For each incoming binary audio chunk:

1. Gateway receives bytes.
2. Gateway transform pipeline runs:
   - sample alignment
   - PCM decode to float
   - stereo/multi-channel downmix to mono
   - streaming resample to 16kHz
   - encode to signed 16-bit little-endian
   - WebRTC APM processing in exact 10 ms frames
3. Gateway forwards transformed bytes to WhisperLiveKit upstream.
4. WhisperLiveKit processes chunk(s), updates internal state, emits transcript JSON snapshots.
5. Gateway relays those JSON updates back to client.

## 4.4 End-of-stream and finalization

1. Client sends JSON `{ "type": "end_of_stream" }`.
2. Gateway flushes resampler/APM tail audio and forwards it upstream.
3. Gateway signals upstream EOS by sending an empty binary frame (`b""`).
4. WhisperLiveKit transitions to stopping mode, flushes pending processing.
5. WhisperLiveKit emits final updates then `{"type":"ready_to_stop"}`.
6. Client waits for `ready_to_stop` up to configured drain timeout.

---

## 5. Client Layer Details

## 5.1 WAV client (`audio.py`)

Behavior:

- Loads a `.wav` file with Python `wave`.
- Extracts raw PCM payload (not container header forwarding).
- Computes chunk size from `chunk_ms`.
- Sends chunks with optional wall-clock pacing (`sleep(chunk_ms / 1000)`).
- Sends `audio_config` before audio and `end_of_stream` after audio.
- Prints transcript updates by combining committed `lines[]` and `buffer_transcription`.

Complexity:

- Time: `O(n)` over samples/chunks.
- Memory: loads full WAV payload in memory once.

## 5.2 Mic client (`mic.py`)

Behavior:

- Uses `sounddevice.InputStream` callback in `int16`.
- Callback enqueues bytes to async queue (`maxsize=256`) for websocket sender task.
- Backpressure protection: if queue full, chunks are dropped and counted.
- Sends `audio_config` at connect and `end_of_stream` on stop.

Operational implication:

- On overload, dropped chunks can degrade ASR continuity.
- Logs explicitly warn with dropped chunk count.

---

## 6. Gateway Layer Deep Dive (`server.py`)

## 6.1 Session/concurrency model

- Single active client enforced with `asyncio.Lock` (`attach_client`).
- A dedicated upstream receiver task relays all WhisperLiveKit messages to active client.
- On client disconnect, gateway closes upstream session to clear per-session model state.

Implication:

- Current design is intentionally single-session. Multi-tenant concurrency would require architectural changes (per-client upstream sessions or shared multiplexing protocol).

## 6.2 Audio transform internals

Pipeline per chunk:

1. **Sample boundary alignment**
   - Prevents splitting mid-sample by tracking byte remainder.

2. **PCM decode**
   - Supports sample widths 8/16/24/32-bit.
   - Converts to normalized float32 (`[-1, 1]` range intent).

3. **Downmix**
   - If channels > 1, averages channels to mono.

4. **Resample**
   - Streaming resample via `soxr.ResampleStream`.
   - Output target fixed at 16kHz.

5. **Encode**
   - Float32 -> signed 16-bit little-endian bytes.

6. **WebRTC APM**
   - Processes exact 10 ms frames.
   - Current initialization enables NS and VAD.
   - Frames buffered until full 10 ms frame is available.

7. **Flush logic**
   - On EOS, flush resampler with `last=True`.
   - If APM input has leftover partial frame, zero-pad to full frame, process, then trim pad from output.
   - This prevents losing tail audio.

## 6.3 Control messages handled by gateway

- `audio_config`: set source format for transform.
- `reset`: reset transform state and reconnect upstream session.
- `end_of_stream`: flush transform, signal upstream EOS, return `end_of_stream_ok`.

Error strategy:

- Upstream send retries once with reconnect.
- Gateway returns structured error JSON to client if upstream unavailable.

---

## 7. WhisperLiveKit Processing Deep Dive

## 7.1 Server boundary (`basic_server.py`)

Per websocket connection:

- Creates an `AudioProcessor`.
- Starts processor tasks (`create_tasks`).
- Receives binary messages and forwards each to `process_audio`.
- Sends incremental `FrontData` JSON updates.
- Sends `ready_to_stop` when generator completes.

Note:

- In PCM mode, browser clients use AudioWorklet path; gateway clients already send PCM.

## 7.2 `AudioProcessor` architecture

Main responsibilities:

1. Input buffering and chunking.
2. VAC/VAD-driven speech/silence transitions.
3. Dispatch to worker queues:
   - transcription queue
   - diarization queue (optional)
   - translation queue (optional)
4. State accumulation (`State` + token buffers).
5. Periodic formatting into frontend payloads.

Internal tasks:

- `transcription_processor`
- `diarization_processor` (if enabled)
- `translation_processor` (if enabled)
- `results_formatter`
- `watchdog`
- `ffmpeg_stdout_reader` (only when not in PCM mode)

## 7.3 PCM buffering cadence

Key parameters:

- `sample_rate = 16000`
- `bytes_per_sample = 2`
- processing threshold = `sample_rate * vac_chunk_size * 2` bytes when VAC enabled
- default `vac_chunk_size = 0.04s`, so chunks process around 40 ms cadence

If message is empty:

- Interpreted as EOS.
- Processor enters stopping mode.
- Remaining PCM is flushed.
- Sentinel markers are pushed so worker tasks can drain/finish.

## 7.4 VAC / silence handling

When VAC enabled:

- `FixedVADIterator` runs over PCM, internally in 512-sample windows.
- Emits speech start/end events.
- Processor starts/ends silence segments and routes only active speech for ASR.
- Long silence threshold (`>5s`) is represented in token stream and influences segmentation state.

Why this matters:

- Reduces unnecessary ASR compute during no-speech regions.
- But introduces state-machine complexity and edge-case timing behavior.

## 7.5 ASR backend and policy selection (`core.py`)

`TranscriptionEngine` is a singleton and loads models once.

Policy and backend:

- Default policy in config: `simulstreaming`.
- Default backend: `auto`.
- `auto` backend resolution chooses fastest available compatible backend.

Policy branches:

- SimulStreaming (`AlignAtt`) for low-latency incremental decoding.
- LocalAgreement (WhisperStreaming-style) as alternative backend policy.
- Voxtral backends also supported when selected.

## 7.6 Output formatting (`tokens_alignment.py` + `results_formatter`)

`results_formatter` runs every ~50 ms:

1. Pulls newly produced tokens/diarization/translation from state.
2. Builds `lines` (validated segments) and buffer strings.
3. Computes lag-like metadata:
   - `remaining_time_transcription`
   - `remaining_time_diarization`
4. Emits update only if content changed vs last response.

Payload semantics:

- `lines`: committed, stable text segments.
- `buffer_transcription`: temporary hypothesis not yet fully committed.
- `status`: `active_transcription` or `no_audio_detected`.

---

## 8. Data Transformations Summary

## 8.1 Input formats accepted by gateway

- Arbitrary PCM layout declared via `audio_config`:
  - sample_rate: any positive int
  - channels: any positive int
  - sample_width: 1/2/3/4 bytes

## 8.2 Normalization performed

Always normalized before upstream:

1. Mono
2. 16kHz
3. s16le
4. Optional APM processing

This creates a stable, predictable upstream signal contract independent of client capture format.

## 8.3 Output data products

Primary:

- Incremental transcript JSON updates over websocket.

Auxiliary (runtime):

- Logs with processing status/errors.
- Session metrics in WhisperLiveKit at cleanup (RTF/latency/counters).

No persistent DB storage is implemented in current pipeline code.

---

## 9. Complexity and Performance Characteristics

## 9.1 Computational complexity

Per chunk, gateway operations are linear in chunk size:

- decode/downmix/resample/APM are `O(n)`.

WhisperLiveKit ASR inference dominates runtime cost:

- ASR complexity depends on model size/policy/beam settings.

## 9.2 Latency contributors

Main latency budget components:

1. Client capture block size (`chunk_ms` or `block_ms`).
2. Gateway transform buffering (especially APM 10ms framing).
3. VAC chunk threshold/cadence.
4. Model inference time.
5. Results formatter cycle (50 ms sleep interval).

## 9.3 Memory and buffering

- Client mic queue bounded (`maxsize=256`), drop-on-overflow.
- Gateway keeps small streaming buffers/remainders.
- WhisperLiveKit keeps PCM buffer + ASR hypothesis/context buffers.
- Long sessions rely on trimming policies to avoid unbounded growth.

---

## 10. Reliability, Fault Handling, and Operational Behavior

## 10.1 Gateway resilience

- Upstream send retries once on failure with reconnect.
- Explicit error payloads returned to client.
- On client disconnect, upstream websocket is closed to reset session state cleanly.

## 10.2 WhisperLiveKit resilience

- Watchdog monitors worker task failures.
- FFmpeg manager has explicit failed state and error callbacks (for non-PCM mode).
- Cleanup cancels all running tasks and logs session metrics.

## 10.3 Known operational constraints

- Single active gateway client.
- No built-in auth in gateway websocket endpoint.
- No TLS termination in gateway itself (can be placed behind reverse proxy).

---

## 11. Security and Data Governance Notes

Current implementation characteristics:

- Transport: plain websocket by default (`ws://`), not `wss://`.
- Authentication: none at gateway level.
- Authorization: none at gateway level.
- Persistence: no built-in transcript/audio database storage in this code path.
- Logging: runtime logs may expose operational metadata and can include text flow depending on logger level/settings.

Enterprise recommendation:

1. Deploy behind authenticated API gateway / reverse proxy.
2. Enforce TLS (`wss://`) externally.
3. Define log redaction policy for transcript content.
4. Add tenant/session identity and audit hooks.

---

## 12. Important Documentation Drift (Must Mention in Presentation)

Top-level `README.md` currently documents:

- experiment harness scripts (`baseline`, `sweep`, `isolate`)
- directories/files not present here (`harness/`, `gateway.py`, `test_client.py`, `best_config.json`, etc.)

Current code actually provides:

- `server.py` gateway
- `audio.py` WAV client
- `mic.py` mic client
- `WhisperLiveKit` upstream engine

This is a governance point: architecture docs and code should be synchronized before formal rollout.

---

## 13. Suggested Corporate Presentation Storyline

Use this narrative sequence:

1. Business need
   - Low-latency streaming transcription for noisy real-world audio.
2. Architectural approach
   - Dedicated gateway for audio normalization + robust upstream ASR engine.
3. Data flow
   - Walk byte-to-text pipeline from capture to committed transcript.
4. Complexity management
   - Explain stateful streaming, silence handling, and incremental hypothesis commitment.
5. Reliability controls
   - Retries, sentinels, clean shutdown, watchdog, bounded queues.
6. Current limitations and roadmap
   - single-session gateway, security hardening, docs drift remediation.

---

## 14. Demo Runbook (WSL-Based)

Given your environment constraint, run through Ubuntu + venv:

```bash
wsl -d Ubuntu
cd /mnt/e/dev/asr-experiment
source .venv/bin/activate
```

Start WhisperLiveKit (example):

```bash
wlk --pcm-input --host 0.0.0.0 --port 8675 --model large-v3 --lan en
```

Start gateway:

```bash
python streaming-pipeline/server.py --host 0.0.0.0 --port 8080 --wlk-url ws://127.0.0.1:8675/asr
```

Run WAV client:

```bash
python streaming-pipeline/audio.py --filename streaming-pipeline/samples/teo.wav --ws-url ws://127.0.0.1:8080/asr
```

Or run mic client:

```bash
python streaming-pipeline/mic.py --ws-url ws://127.0.0.1:8080/asr
```

---

## 15. Strategic Roadmap (Technical)

Priority order:

1. Documentation alignment
   - update README to match current executable architecture.
2. Multi-session support
   - remove single-client lock design in gateway; isolate per-client upstream state.
3. Security hardening
   - auth, TLS termination, request limits, origin controls.
4. Observability
   - structured metrics export (latency percentiles, queue depth, drops).
5. Production controls
   - health checks, graceful restart strategy, capacity and load tests.

---

## 16. Final One-Sentence Summary

This system is a stateful, low-latency streaming ASR pipeline where your custom gateway standardizes raw audio into a stable 16k mono PCM contract and WhisperLiveKit performs incremental speech decoding and transcript commitment with silence-aware buffering and policy-driven streaming inference.
