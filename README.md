# Streaming Pipeline

Real-time ASR experiment harness for WhisperLiveKit. Preprocesses audio via WebRTC APM, streams to WhisperLiveKit over WebSocket, scores WER against ground truth.

## Architecture

```
WAV (48kHz)
    │
    ▼
┌───────────────┐     ┌──────────────┐     ┌───────────────┐     ┌──────────────────┐
│ Audio Chunking│────▶│ WebRTC APM   │────▶│ Resample      │────▶│ WhisperLiveKit   │
│ (simulated    │     │ (NS, AGC,    │     │ 48→16kHz      │     │ Server (large-v3,│
│  real-time)   │     │  HPF)        │     │ (soxr)        │     │  mlx-whisper,    │
└───────────────┘     └──────────────┘     └───────────────┘     │  localagreement) │
                                                                  └────────┬─────────┘
                                                                           │
                                                                           ▼
                                                                    ┌──────────────┐
                                                                    │ WebSocket    │
                                                                    │ Client       │
                                                                    └──────┬───────┘
                                                                           │
                                                                           ▼
                                                                    ┌──────────────┐
                                                                    │ WER Scoring  │
                                                                    │ (jiwer)      │
                                                                    └──────────────┘
```

The primary path uses noise cancellation (NC). When NC is disabled, raw WAV bytes (header + PCM) are streamed directly to the server, bypassing APM and resampling — this serves as the baseline for measuring NC improvement.

## Installation

```bash
git clone <repo-url>
cd asr-experiments-whisper

# WhisperLiveKit (local clone — separate venv recommended)
git clone https://github.com/QuentinFuxa/WhisperLiveKit.git
cd WhisperLiveKit
python -m venv .venv && source .venv/bin/activate
pip install -e .
deactivate && cd ..

# Harness + APM dependencies
pip install websockets jiwer fastapi uvicorn soxr numpy livekit
```

WebRTC APM helpers are vendored in `apm/` — no external sibling directories needed.

## Usage

All commands go through the unified entry point `run.py`. The server auto-starts and stops for each run — no manual server management needed.

```
python streaming-pipeline/run.py <command> [args]
```

### `baseline`

Runs all test samples with the current best server config (APM enabled). Establishes the tuned WER floor to measure further improvements against.

```bash
python streaming-pipeline/run.py baseline
```

- **Tests:** WhisperLiveKit transcription accuracy with the best-known configuration
- **Output:** Per-sample WER table to stdout, appends to `docs/baseline-history.md`

### `experiments [NAME]`

Runs server parameter experiments (SERV-01 through SERV-07). Each experiment isolates a single server parameter change — backend policy, chunk size, beam count, VAC, buffer trimming, etc. — and measures the WER delta against baseline.

```bash
python streaming-pipeline/run.py experiments           # run all SERV-XX
python streaming-pipeline/run.py experiments SERV-01    # run only SERV-01 variants
python streaming-pipeline/run.py experiments combined   # run combined config
```

- **NAME:** Optional prefix filter. Matches any experiment label starting with the given string (e.g. `SERV-03` runs all chunk-size variants)
- **Tests:** Individual server parameter impact on WER (one variable at a time)
- **Output:** Ranked leaderboard written to `docs/02-server-results.md`

### `sweep`

Runs a 27-combo cross-product grid search over three parameters: VAD threshold (0.15, 0.20, 0.25), noise gate dBFS (-45, -50, -55), and chunk size (0.5s, 1.0s, 1.5s). After the coarse sweep, the top 3 configs are validated with 5 runs each to get stable median WER.

```bash
python streaming-pipeline/run.py sweep
```

- **Tests:** Multi-parameter interaction effects; finds globally optimal config
- **Output:** `sweep-results.json` with coarse results, top-3 validation data, and best config. Resumes automatically if interrupted (skips already-completed combos)

### `isolate`

Runs 5 repeated trials using the current best config from `best_config.json`. Validates stability and checks for hallucination (specifically the dieselengine "Yeah" repetition pattern).

```bash
python streaming-pipeline/run.py isolate
```

- **Tests:** Reproducibility — all samples must achieve <5% median WER across 5 runs, hallucination rate must be <=1/5
- **Output:** PASS/FAIL summary to stdout. Exit code 0 = pass, 1 = fail

### `gateway`

A FastAPI WebSocket server that sits between a live audio client and WhisperLiveKit, applying the same APM pipeline (noise suppression + AGC + HPF + optional enhancement + resample to 16kHz) used by the harness.

```
Client (mic/WAV/Solution) ──WS──▶ Gateway (:8080/asr) ──APM+resample──▶ WhisperLiveKit (:8765/asr) ──transcripts──▶ Client
```

The gateway reuses `async_process_apm_streaming()` from `apm/` — the same code path as the harness — so APM behavior is identical whether running offline experiments or serving live audio.

**Handshake protocol:** the first WebSocket message can be either a JSON config object `{"sample_rate": 48000, "channels": 2}` or raw audio bytes. If JSON, the gateway uses the declared sample rate and channel count; if raw bytes, it defaults to 48kHz mono s16le.

```bash
python streaming-pipeline/gateway.py [--host HOST] [--port PORT] [--whisper-port PORT] [--enhance] [--config PATH] [--test] [--log-level LEVEL]
```

| Flag | Default | Description |
|------|---------|-------------|
| `--host` | `0.0.0.0` | Gateway listen address |
| `--port` | `8080` | Gateway listen port |
| `--whisper-port` | `8765` | WhisperLiveKit backend port |
| `--enhance` | from config | Enable post-APM enhancement (overrides config) |
| `--config` | `best_config.json` | Path to config JSON — controls model, server params, APM enhancement settings |
| `--test` | off | Start gateway, stream `samples/catscan.wav` through it, print final transcription, then exit |
| `--log-level` | `info` | Logging level |

The gateway auto-starts and stops a WhisperLiveKit subprocess, same as the harness.

### `all`

Runs `baseline`, then `experiments`, then `isolate` sequentially. Useful for a full end-to-end evaluation from scratch.

```bash
python streaming-pipeline/run.py all
```

Individual scripts are also available under `scripts/` for direct use.

## Data Flow

Each sample flows through per-chunk preprocessing interleaved with real-time streaming, all driven by `harness/runner.py:run_sample()`. Each 10ms frame is read, processed, and sent before advancing to the next — matching real microphone behavior where capture and processing happen within the same frame window.

```
             Per-sample pipeline (NC path, per-chunk)
             ────────────────────────────────────────
 WAV (48kHz) ──┬─ read 10ms ─▶ APM ─▶ enhance ─▶ resample 16kHz ─▶ WS send ──┬─▶ VAD ─▶ Whisper
               └───────────────── repeat per frame (paced to wall clock) ───────┘
```

1. **Server lifecycle** — `harness/runner.py:start_server()` spawns a WhisperLiveKit subprocess on `127.0.0.1:8765`. When NC is enabled, `--pcm-input` is passed so the server accepts raw s16le PCM instead of WAV. `stop_server()` tears it down after the run.

2. **Per-chunk audio preprocessing + streaming (NC path)** — Inside `run_sample()`, `apm/stream_livekit_asr.py:process_apm_streaming()` returns a generator that reads each 10ms WAV frame at 48kHz, applies WebRTC APM (noise suppression, AGC, high-pass filter), optionally runs `_enhance_samples()` (noise gate + gain + limiter), and resamples to 16kHz via `soxr.ResampleStream`. Each yielded chunk is immediately sent over the WebSocket, paced to wall clock. No upfront full-file preprocessing — audio flows frame-by-frame as it would from a live microphone.

3. **Non-NC path** — When NC is disabled, `run_sample()` streams the raw WAV file bytes (header first, then 10ms PCM frames) directly to the server. The server's ffmpeg frontend handles decoding. This path is used for baseline measurements.

4. **Real-time WebSocket streaming** — `run_sample()` connects to `ws://127.0.0.1:8765/asr` and iterates the streaming generator, sending each chunk as it's produced. With NC, the server receives raw 16kHz s16le PCM — traffic identical to a live microphone. Server-side: VAD → Whisper large-v3 (mlx-whisper, localagreement) → incremental FrontData responses containing committed `lines[]` and a partial `buffer_transcription`.

5. **Transcript extraction** — Committed line segments are concatenated with the buffer from the final FrontData message to produce the full hypothesis.

6. **WER scoring** — `harness/scoring.py:score_sample()` normalizes ref and hyp (lowercase, strip punctuation, digit normalization "one" → "1"), computes WER via jiwer, and returns an alignment diff.

7. **History logging** — `harness/runner.py:append_history()` appends a timestamped Markdown row to `docs/baseline-history.md`.

## Results

3 noisy English samples — counting speech with real-world background noise.

| Sample | WER |
|--------|-----|
| car70 | 5.0% |
| catscan | 0.0% |
| dieselengine | 0.0% |
| **avg** | **1.67%** |

Hallucinations: 0/5 validation runs.

**Best config:** large-v3, localagreement, 0.5s chunks, VAD=0.15, noise gate=-50 dBFS. See `best_config.json`.

### `test_client`

Standalone WebSocket client that streams WAV samples to a running gateway and prints transcriptions. Unlike `--test` (which starts/stops its own gateway), this connects to an already-running instance.

```bash
python streaming-pipeline/test_client.py                          # stream catscan.wav
python streaming-pipeline/test_client.py --sample dieselengine.wav # specific sample
python streaming-pipeline/test_client.py --all                     # all 3 samples
python streaming-pipeline/test_client.py --gateway-url ws://host:8080/asr  # remote gateway
```

| Flag | Default | Description |
|------|---------|-------------|
| `--sample` | `catscan.wav` | WAV file name in `samples/` or absolute path |
| `--all` | off | Run all 3 samples sequentially |
| `--gateway-url` | `ws://127.0.0.1:8080/asr` | Gateway WebSocket URL |

Requires a gateway running separately (`python streaming-pipeline/gateway.py`).

## Project Structure

```
streaming-pipeline/
├── run.py                      # Unified entry point (harness)
├── gateway.py                  # WebSocket APM gateway for live audio clients
├── test_client.py              # Standalone WS client for testing a running gateway
├── best_config.json            # Optimal config
├── Complete-Pipeline-Results.md # Full results narrative
├── sweep-results.json          # Raw sweep data
├── apm/                        # Vendored WebRTC APM audio processing
│   ├── __init__.py
│   ├── stream_livekit_asr.py   # APM + resample + streaming pipeline
│   └── helpers.py              # Low-level APM frame helpers
├── harness/                    # WebSocket client, WER scorer, runner
├── scripts/                    # All runnable scripts
│   ├── run_baseline.py         # Baseline runner
│   ├── run_experiment.py       # SERV-XX experiment runner
│   ├── integration_sweep.py    # Sweep + isolation test
│   ├── resampling_validation.py # Verify APM resampling accuracy
│   ├── apm_grid_search.py      # APM parameter grid search
│   ├── vad_threshold_sweep.py  # VAD threshold sweep
│   └── plots/                  # Generated plot outputs
├── samples/                    # WAV test audio (48kHz mono, resampled by APM)
├── ground_truth/               # Reference transcripts
└── docs/                       # Per-phase result docs
```
