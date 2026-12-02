#!/usr/bin/env python3
"""
Reproducible 5-workload latency & throughput benchmark for EmbeddingGemma 2
against any OpenAI-compatible /v1/embeddings endpoint (e.g. embeddinggemma2-jetha).

Workloads:
  1. text_short  b=1   (single short query)
  2. text_short  b=16  (batched short queries)
  3. text_256    b=8   (8 x ~256-token passages)
  4. image_256   b=1   (synthetic 512x512 RGB PNG -> 256+ vision tokens, or --image PATH)
  5. audio_3s    b=1   (synthetic 3.0s 16 kHz PCM WAV -> Conformer audio encoder, or --audio PATH)

Uses unique per-iteration nonce tokens on text so the server response cache is bypassed.
"""

import argparse
import base64
import io
import json
import math
import statistics
import struct
import time
import urllib.request
import zlib


def make_png_rgb(width: int, height: int) -> bytes:
    """Generate a deterministic, non-trivial RGB PNG without external dependencies."""
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # filter type 0
        for x in range(width):
            raw.append((x * 3 + y * 5) & 0xFF)
            raw.append((x * 7 ^ y * 11) & 0xFF)
            raw.append(((x + y) * 2) & 0xFF)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), level=1))
        + chunk(b"IEND", b"")
    )


def make_wav_16k(seconds: float = 3.0) -> bytes:
    """Generate a deterministic 16 kHz mono 16-bit PCM WAV."""
    sr = 16000
    n = int(sr * seconds)
    samples = bytearray()
    for i in range(n):
        t = i / sr
        v = int(12000 * (0.6 * math.sin(2 * math.pi * 440 * t) + 0.4 * math.sin(2 * math.pi * 880 * t)))
        samples += struct.pack("<h", v)
    data_sz = len(samples)
    hdr = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + data_sz, b"WAVE",
        b"fmt ", 16, 1, 1, sr, sr * 2, 2, 16,
        b"data", data_sz,
    )
    return hdr + bytes(samples)


def post_embeddings(url: str, payload: dict) -> tuple[float, int]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/embeddings",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    dt_ms = (time.perf_counter() - t0) * 1000.0
    dim = len(res["data"][0]["embedding"])
    return dt_ms, dim


def bench(name: str, url: str, make_payload, warmup: int, iters: int, batch_size: int = 1) -> None:
    for i in range(warmup):
        post_embeddings(url, make_payload(f"warm-{i}"))
    times = []
    dim = 0
    for i in range(iters):
        dt, dim = post_embeddings(url, make_payload(f"iter-{i}-{time.monotonic_ns()}"))
        times.append(dt)
    med = statistics.median(times)
    mn = min(times)
    tp = (batch_size / (med / 1000.0))
    print(f"{name:18s} | median {med:7.2f} ms | min {mn:7.2f} ms | {tp:6.1f} emb/s | dim={dim}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark EmbeddingGemma 2 /v1/embeddings latency & throughput")
    ap.add_argument("--url", default="http://127.0.0.1:42666", help="Server base URL")
    ap.add_argument("--model", default="embeddinggemma-2", help="Model name")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--image", help="Optional path to a PNG/JPEG image for image_256 benchmark")
    ap.add_argument("--audio", help="Optional path to a WAV file for audio_3s benchmark")
    ap.add_argument("--text-only", action="store_true", help="Skip image and audio workloads")
    args = ap.parse_args()

    long_passage = (
        "AMD Vega 10 gfx900 was the first GCN architecture with Rapid Packed Math, "
        "executing two FP16 fused multiply-add operations per cycle via v_pk_fma_f16. "
    ) * 10  # ~256 tokens

    print(f"Benchmarking {args.url} (model={args.model}, warmup={args.warmup}, iters={args.iters})")
    print("-" * 78)

    bench(
        "text_short b=1",
        args.url,
        lambda tag: {"model": args.model, "input": [f"What is Rapid Packed Math on gfx900? [{tag}]"]},
        args.warmup, args.iters, batch_size=1,
    )
    bench(
        "text_short b=16",
        args.url,
        lambda tag: {
            "model": args.model,
            "input": [f"Query {k}: packed fp16 shaders on Vega 10 [{tag}-{k}]" for k in range(16)],
        },
        args.warmup, args.iters, batch_size=16,
    )
    bench(
        "text_256 b=8",
        args.url,
        lambda tag: {
            "model": args.model,
            "input": [f"Passage {k} [{tag}-{k}]: {long_passage}" for k in range(8)],
        },
        args.warmup, args.iters, batch_size=8,
    )

    if not args.text_only:
        img_bytes = open(args.image, "rb").read() if args.image else make_png_rgb(512, 512)
        img_b64 = base64.b64encode(img_bytes).decode("ascii")
        img_mime = "image/jpeg" if (args.image and args.image.lower().endswith((".jpg", ".jpeg"))) else "image/png"
        bench(
            "image_256 b=1",
            args.url,
            lambda tag: {
                "model": args.model,
                "input": [{"type": "image_url", "image_url": {"url": f"data:{img_mime};base64,{img_b64}"}}],
            },
            args.warmup, args.iters, batch_size=1,
        )

        wav_bytes = open(args.audio, "rb").read() if args.audio else make_wav_16k(3.0)
        wav_b64 = base64.b64encode(wav_bytes).decode("ascii")
        bench(
            "audio_3s b=1",
            args.url,
            lambda tag: {
                "model": args.model,
                "input": [{"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}}],
            },
            args.warmup, args.iters, batch_size=1,
        )


if __name__ == "__main__":
    main()
