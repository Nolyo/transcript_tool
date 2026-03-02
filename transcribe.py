#!/usr/bin/env python3
"""Transcribe a video file using OpenAI Whisper API or local faster-whisper."""

import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path

from pydub import AudioSegment

MAX_FILE_SIZE = 25 * 1024 * 1024  # 25 MB
CHUNK_SIZE = 20 * 1024 * 1024  # 20 MB target per chunk


def extract_audio(video_path: str) -> AudioSegment:
    """Extract audio from video file as AudioSegment."""
    print(f"Extracting audio from {video_path}...")
    return AudioSegment.from_file(video_path)


def export_to_mp3(audio: AudioSegment, path: str) -> None:
    """Export AudioSegment to MP3 file."""
    audio.export(path, format="mp3", bitrate="128k")


def split_audio(audio: AudioSegment, max_size: int = CHUNK_SIZE) -> list[AudioSegment]:
    """Split audio into chunks that fit under max_size when exported as MP3."""
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=True) as tmp:
        export_to_mp3(audio, tmp.name)
        total_size = Path(tmp.name).stat().st_size

    if total_size <= max_size:
        return [audio]

    num_chunks = (total_size // max_size) + 1
    chunk_duration_ms = len(audio) // num_chunks
    chunks = []
    for i in range(num_chunks):
        start = i * chunk_duration_ms
        end = min((i + 1) * chunk_duration_ms, len(audio))
        chunks.append(audio[start:end])

    print(f"Audio split into {len(chunks)} chunks")
    return chunks


def transcribe_audio(client, audio: AudioSegment, language: str | None, offset_sec: float = 0.0) -> list[dict]:
    """Transcribe an audio segment via Whisper API. Returns list of {start, text}."""
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        export_to_mp3(audio, tmp.name)
        tmp_path = tmp.name

    try:
        with open(tmp_path, "rb") as f:
            kwargs = {
                "model": "whisper-1",
                "file": f,
                "response_format": "verbose_json",
                "timestamp_granularities": ["segment"],
            }
            if language:
                kwargs["language"] = language

            response = client.audio.transcriptions.create(**kwargs)

        segments = []
        for seg in response.segments:
            segments.append({"start": seg.start + offset_sec, "text": seg.text.strip()})
        return segments
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def transcribe_local(audio_path: str, model_size: str, language: str | None) -> list[dict]:
    """Transcribe audio using local faster-whisper. Returns list of {start, text}."""
    from faster_whisper import WhisperModel
    import ctranslate2

    if ctranslate2.get_cuda_device_count() > 0:
        device, compute_type = "cuda", "float16"
        print(f"Using GPU (CUDA) with {model_size} model")
    else:
        device, compute_type = "cpu", "int8"
        print(f"Using CPU with {model_size} model")

    model = WhisperModel(model_size, device=device, compute_type=compute_type)

    print("Transcribing...")
    kwargs = {"beam_size": 5}
    if language:
        kwargs["language"] = language
    segments_iter, info = model.transcribe(audio_path, **kwargs)

    if not language:
        print(f"Detected language: {info.language} ({info.language_probability:.0%} confidence)")

    segments = []
    for seg in segments_iter:
        segments.append({"start": seg.start, "text": seg.text.strip()})
        progress = seg.end / info.duration * 100
        print(f"\rProgress: {progress:.0f}%", end="", flush=True)
    print()
    return segments


def format_timestamp(seconds: float) -> str:
    """Format seconds as [HH:MM:SS]."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"[{h:02d}:{m:02d}:{s:02d}]"


def main():
    parser = argparse.ArgumentParser(description="Transcribe a video file using OpenAI Whisper or local faster-whisper.")
    parser.add_argument("video", help="Path to the video file")
    parser.add_argument("-o", "--output", help="Output file path (default: <video>.txt)")
    parser.add_argument("-l", "--language", help="Language code (default: auto-detect)")
    parser.add_argument(
        "-b", "--backend",
        choices=["openai", "local"],
        default="openai",
        help="Transcription backend (default: openai)",
    )
    parser.add_argument(
        "-m", "--model",
        default="large-v3",
        choices=["tiny", "base", "small", "medium", "large-v2", "large-v3"],
        help="Model size for local backend (default: large-v3)",
    )
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        print(f"Error: file not found: {video_path}", file=sys.stderr)
        sys.exit(1)

    if args.output:
        output_path = Path(args.output)
    else:
        output_dir = Path(__file__).resolve().parent / "output"
        output_dir.mkdir(exist_ok=True)
        output_path = output_dir / video_path.with_suffix(".txt").name

    # Extract audio (common to both backends)
    t0 = time.time()
    audio = extract_audio(str(video_path))
    extraction_time = time.time() - t0
    print(f"Audio extraction: {extraction_time:.1f}s")

    t0 = time.time()
    if args.backend == "local":
        # Export audio to a temp mp3 for faster-whisper
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            export_to_mp3(audio, tmp.name)
            tmp_path = tmp.name
        try:
            all_segments = transcribe_local(tmp_path, args.model, args.language)
        finally:
            Path(tmp_path).unlink(missing_ok=True)
    else:
        from dotenv import load_dotenv
        from openai import OpenAI

        load_dotenv()
        client = OpenAI()
        chunks = split_audio(audio)

        all_segments = []
        offset = 0.0
        for i, chunk in enumerate(chunks):
            if len(chunks) > 1:
                print(f"Transcribing chunk {i + 1}/{len(chunks)}...")
            else:
                print("Transcribing...")
            segments = transcribe_audio(client, chunk, args.language, offset_sec=offset)
            all_segments.extend(segments)
            offset += len(chunk) / 1000.0  # pydub uses milliseconds
    transcription_time = time.time() - t0
    print(f"Transcription: {transcription_time:.1f}s")
    print(f"Total: {extraction_time + transcription_time:.1f}s")

    lines = [f"{format_timestamp(seg['start'])} {seg['text']}" for seg in all_segments]
    result = "\n".join(lines)

    output_path.write_text(result, encoding="utf-8")

    # Move video to output directory
    video_dest = output_path.parent / video_path.name
    if video_path.resolve() != video_dest.resolve():
        shutil.move(str(video_path), str(video_dest))
        print(f"Video moved to {video_dest}")

    print(f"Transcription saved to {output_path}")


if __name__ == "__main__":
    main()
