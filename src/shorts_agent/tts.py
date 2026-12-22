"""Local M1 TTS engine: Kokoro-82M (offline default) with Edge-TTS fallback."""

from __future__ import annotations

import asyncio
from pathlib import Path
import subprocess
from typing import Tuple

import httpx
import numpy as np
import soundfile as sf

from shorts_agent.config import AppConfig
from shorts_agent.models import RenderJob


KOKORO_CACHE_DIR = Path.home() / ".cache" / "shorts_agent" / "kokoro"
KOKORO_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
)
KOKORO_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"
)


def _download_if_missing(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 1024:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=180.0) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                f.write(chunk)
    tmp.replace(dest)
    return dest


def _ensure_kokoro_assets() -> Tuple[Path, Path]:
    model_path = _download_if_missing(
        KOKORO_MODEL_URL, KOKORO_CACHE_DIR / "kokoro-v1.0.onnx"
    )
    voices_path = _download_if_missing(
        KOKORO_VOICES_URL, KOKORO_CACHE_DIR / "voices-v1.0.bin"
    )
    return model_path, voices_path


def _synthesize_kokoro(
    text: str, out_wav: Path, voice: str = "af_heart", speed: float = 1.05, lang: str = "en-us"
) -> float:
    from kokoro_onnx import Kokoro

    model_path, voices_path = _ensure_kokoro_assets()
    kokoro = Kokoro(str(model_path), str(voices_path))
    samples, sample_rate = kokoro.create(text, voice=voice, speed=speed, lang=lang)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), np.asarray(samples, dtype=np.float32), sample_rate)
    return float(len(samples) / sample_rate)


async def _synthesize_edge_async(text: str, out_mp3: Path, voice: str, speed: float) -> None:
    import edge_tts

    pct = int(round((speed - 1.0) * 100))
    rate = f"{pct:+d}%"
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    await communicate.save(str(out_mp3))


def _synthesize_edge(text: str, out_wav: Path, voice: str, speed: float = 1.0) -> float:
    tmp_mp3 = out_wav.with_suffix(".edge.mp3")
    asyncio.run(_synthesize_edge_async(text, tmp_mp3, voice=voice, speed=speed))
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(tmp_mp3),
                "-ar",
                "48000",
                "-ac",
                "1",
                str(out_wav),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    finally:
        tmp_mp3.unlink(missing_ok=True)

    info = sf.info(str(out_wav))
    return float(info.duration)


def synthesize_text(
    text: str,
    out_wav: Path,
    cfg: AppConfig,
    engine_override: str | None = None,
    voice_override: str | None = None,
    speed_override: float | None = None,
) -> tuple[Path, float, str]:
    """
    Synthesize speech to WAV using Kokoro-82M (default offline) with Edge-TTS fallback.
    Returns (wav_path, duration_sec, engine_used).
    """
    engine = (engine_override or cfg.tts.engine).lower()
    speed = speed_override if speed_override is not None else cfg.tts.kokoro_speed
    lang = cfg.tts.language.lower()

    # Non-English defaults cleanly to Edge-TTS unless Kokoro is explicitly requested
    if engine == "kokoro" and lang.startswith("en"):
        voice = voice_override or cfg.tts.kokoro_voice
        try:
            dur = _synthesize_kokoro(text, out_wav, voice=voice, speed=speed)
            return out_wav, dur, "kokoro"
        except Exception:
            # Fall back transparently to Edge-TTS if Kokoro assets or ONNX fail
            edge_voice = cfg.tts.edge_voice
            dur = _synthesize_edge(text, out_wav, voice=edge_voice, speed=speed)
            return out_wav, dur, "edge"

    edge_voice = voice_override or cfg.tts.edge_voice
    dur = _synthesize_edge(text, out_wav, voice=edge_voice, speed=speed)
    return out_wav, dur, "edge"


def generate_job_narration(cfg: AppConfig, job: RenderJob, job_dir: Path) -> RenderJob:
    """
    Generate per-scene narration WAVs and concatenate them into audio/narration.wav,
    updating each SceneSpec's `duration_sec` to match real spoken pacing.
    """
    audio_dir = job_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    scene_wavs: list[Path] = []
    total_duration = 0.0
    used_engine = job.tts.engine

    if job.scenes and any(s.narration_segment.strip() for s in job.scenes):
        for scene in job.scenes:
            seg = scene.narration_segment.strip()
            if not seg:
                continue
            seg_wav = audio_dir / f"{scene.scene_id}_vo.wav"
            _, dur, used_engine = synthesize_text(
                seg,
                seg_wav,
                cfg,
                engine_override=job.tts.engine,
                voice_override=job.tts.voice if job.tts.engine == "kokoro" else None,
                speed_override=job.tts.speed,
            )
            # Clamp scene duration cleanly for video diffusion limits (3s–12s)
            scene.duration_sec = round(max(3.0, min(12.0, dur + 0.35)), 2)
            scene_wavs.append(seg_wav)
            total_duration += dur

        concat_list = audio_dir / "vo_concat.txt"
        concat_list.write_text(
            "\n".join(f"file '{p.resolve().as_posix()}'" for p in scene_wavs),
            encoding="utf-8",
        )
        final_wav = audio_dir / "narration.wav"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-ar",
                "48000",
                "-ac",
                "1",
                str(final_wav),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        concat_list.unlink(missing_ok=True)
    else:
        script_text = job.full_script.strip() or job.topic
        final_wav = audio_dir / "narration.wav"
        _, total_duration, used_engine = synthesize_text(
            script_text,
            final_wav,
            cfg,
            engine_override=job.tts.engine,
            speed_override=job.tts.speed,
        )
        if job.scenes:
            per_scene = round(max(3.0, min(12.0, total_duration / len(job.scenes))), 2)
            for scene in job.scenes:
                scene.duration_sec = per_scene

    job.tts.engine = "kokoro" if used_engine == "kokoro" else "edge"
    job.tts.rendered_narration_path = "audio/narration.wav"
    job.music.duration_sec = round(max(15.0, sum(s.duration_sec for s in job.scenes) + 2.0), 1)
    return job
