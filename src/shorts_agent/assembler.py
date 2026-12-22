"""FFmpeg 9:16 vertical video assembly, audio ducking, caption burn-in, and QA sheet."""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any

from shorts_agent.captions import render_caption_overlay_frames
from shorts_agent.config import AppConfig
from shorts_agent.models import RenderJob, ShortTemplate


@lru_cache(maxsize=1)
def ffmpeg_supports_ass() -> bool:
    """Return True if the installed ffmpeg binary includes libass (`ass` filter)."""
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-filters"],
        capture_output=True,
        text=True,
        check=False,
    )
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "ass":
            return True
    return False


def probe_media(path: Path) -> dict[str, Any]:
    """Return parsed ffprobe JSON metadata for a media file."""
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout)


def _normalize_scene_clip(
    input_clip: Path,
    output_clip: Path,
    target_duration: float,
    fps: int = 30,
) -> Path:
    """Scale/center-crop any scene clip to exact 1080x1920 30fps H.264 and match target_duration."""
    info = probe_media(input_clip)
    src_dur = float(info.get("format", {}).get("duration", 0.0) or 0.0)

    cmd = ["ffmpeg", "-y"]
    if src_dur > 0 and src_dur < target_duration:
        cmd += ["-stream_loop", "-1"]
    cmd += [
        "-i",
        str(input_clip),
        "-t",
        f"{target_duration:.3f}",
        "-vf",
        (
            f"scale=1080:1920:force_original_aspect_ratio=increase,"
            f"crop=1080:1920,fps={fps},setsar=1,format=yuv420p"
        ),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "20",
        str(output_clip),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return output_clip


def _escape_ffmpeg_subtitles_path(path: Path) -> str:
    """Escape path characters for FFmpeg's libass `ass=` filter."""
    raw = path.resolve().as_posix()
    return raw.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def _generate_contact_sheet(video_path: Path, out_image: Path) -> Path:
    """Sample 6 evenly spaced frames into a 3x2 contact sheet for fast multimodal QA."""
    info = probe_media(video_path)
    duration = max(1.0, float(info.get("format", {}).get("duration", 10.0) or 10.0))
    fps_val = 6.0 / duration
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-vf",
            f"fps={fps_val:.4f},scale=360:640,tile=3x2",
            "-frames:v",
            "1",
            str(out_image),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    return out_image


def assemble_short(cfg: AppConfig, job: RenderJob, job_dir: Path) -> tuple[Path, Path]:
    """
    Assemble all rendered scene clips, mix audio, burn animated captions, and create QA sheet.
    Returns (final_mp4_path, qa_contact_sheet_path).
    """
    build_dir = job_dir / "_build"
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)

    normalized_clips: list[Path] = []
    for idx, scene in enumerate(job.scenes, start=1):
        if not scene.rendered_clip_path:
            raise FileNotFoundError(f"Scene {scene.scene_id} has no rendered_clip_path")
        raw_clip = job_dir / scene.rendered_clip_path
        if not raw_clip.exists():
            raise FileNotFoundError(f"Missing scene clip file: {raw_clip}")
        norm_clip = build_dir / f"norm_{idx:02d}.mp4"
        _normalize_scene_clip(raw_clip, norm_clip, scene.duration_sec)
        normalized_clips.append(norm_clip)

    if not normalized_clips:
        raise ValueError(f"Job {job.job_id} has no scenes to assemble.")

    # Concatenate normalized clips cleanly
    concat_file = build_dir / "clips.txt"
    concat_file.write_text(
        "\n".join(f"file '{c.resolve().as_posix()}'" for c in normalized_clips),
        encoding="utf-8",
    )
    stitched_video = build_dir / "stitched_video.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-c",
            "copy",
            str(stitched_video),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    video_dur = float(
        probe_media(stitched_video).get("format", {}).get("duration", 10.0) or 10.0
    )

    # Mix audio depending on template
    mixed_audio = build_dir / "mixed_audio.m4a"
    narration_path = (
        job_dir / job.tts.rendered_narration_path
        if job.tts.rendered_narration_path
        else None
    )
    music_path = (
        job_dir / job.music.rendered_audio_path
        if job.music.rendered_audio_path
        else None
    )

    has_narration = bool(narration_path and narration_path.exists())
    has_music = bool(music_path and music_path.exists())

    fade_start = max(0.0, video_dur - 1.5)

    if job.template == ShortTemplate.NARRATED and has_narration and has_music:
        duck_db = cfg.templates.narrated.bgm_duck_db
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(narration_path),
                "-stream_loop",
                "-1",
                "-i",
                str(music_path),
                "-filter_complex",
                (
                    f"[0:a]aresample=48000,loudnorm=I=-16:TP=-1.5:LRA=11[vo];"
                    f"[1:a]aresample=48000,volume={duck_db}dB,"
                    f"afade=t=out:st={fade_start:.2f}:d=1.5[bgm];"
                    f"[vo][bgm]amix=inputs=2:duration=first:dropout_transition=2,"
                    f"alimiter=limit=0.95[aout]"
                ),
                "-map",
                "[aout]",
                "-t",
                f"{video_dur:.3f}",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                str(mixed_audio),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
    elif has_music:
        lufs = cfg.templates.music_video.target_lufs
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-stream_loop",
                "-1",
                "-i",
                str(music_path),
                "-af",
                (
                    f"aresample=48000,loudnorm=I={lufs}:TP=-1.5:LRA=11,"
                    f"afade=t=out:st={fade_start:.2f}:d=1.5"
                ),
                "-t",
                f"{video_dur:.3f}",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                str(mixed_audio),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
    elif has_narration:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(narration_path),
                "-af",
                "aresample=48000,loudnorm=I=-16:TP=-1.5:LRA=11",
                "-t",
                f"{video_dur:.3f}",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                str(mixed_audio),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
    else:
        # Silent fallback track so output always contains a valid AAC stream
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=48000:cl=stereo",
                "-t",
                f"{video_dur:.3f}",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                str(mixed_audio),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    # Burn captions via libass if available, else Pillow RGBA overlay (works on stock Homebrew ffmpeg)
    final_mp4 = job_dir / "final_short.mp4"
    ass_path = job_dir / job.captions_ass_path if job.captions_ass_path else None
    timings_json = job_dir / "captions_words.json"

    if ass_path and ass_path.exists() and ffmpeg_supports_ass():
        escaped = _escape_ffmpeg_subtitles_path(ass_path)
        mux_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(stitched_video),
            "-i",
            str(mixed_audio),
            "-vf",
            f"ass='{escaped}'",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            "-shortest",
            str(final_mp4),
        ]
        subprocess.run(mux_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    elif timings_json.exists():
        overlays = render_caption_overlay_frames(
            timings_json,
            cfg.captions,
            build_dir / "caption_pngs",
        )
        if overlays:
            # Build a timed concat PNG caption stream and composite once via built-in `overlay`
            cap_concat = build_dir / "cap_stream.txt"
            blank_png = build_dir / "caption_pngs" / "blank.png"
            from PIL import Image

            Image.new("RGBA", (1080, 1920), (0, 0, 0, 0)).save(blank_png, format="PNG")
            lines: list[str] = []
            cursor = 0.0
            for png_path, start, end in overlays:
                if start > cursor + 0.02:
                    lines.append(f"file '{blank_png.resolve().as_posix()}'")
                    lines.append(f"duration {start - cursor:.3f}")
                dur = max(0.06, end - max(cursor, start))
                lines.append(f"file '{png_path.resolve().as_posix()}'")
                lines.append(f"duration {dur:.3f}")
                cursor = max(cursor, start) + dur
            if cursor < video_dur:
                lines.append(f"file '{blank_png.resolve().as_posix()}'")
                lines.append(f"duration {max(0.1, video_dur - cursor):.3f}")
            lines.append(f"file '{blank_png.resolve().as_posix()}'")
            cap_concat.write_text("\n".join(lines) + "\n", encoding="utf-8")

            mux_cmd = [
                "ffmpeg",
                "-y",
                "-i",
                str(stitched_video),
                "-i",
                str(mixed_audio),
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(cap_concat),
                "-filter_complex",
                "[0:v][2:v]overlay=0:0:shortest=1,format=yuv420p[vout]",
                "-map",
                "[vout]",
                "-map",
                "1:a:0",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "19",
                "-c:a",
                "copy",
                "-movflags",
                "+faststart",
                "-shortest",
                str(final_mp4),
            ]
            subprocess.run(mux_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        else:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(stitched_video),
                    "-i",
                    str(mixed_audio),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "copy",
                    "-movflags",
                    "+faststart",
                    "-shortest",
                    str(final_mp4),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
    else:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(stitched_video),
                "-i",
                str(mixed_audio),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "copy",
                "-movflags",
                "+faststart",
                "-shortest",
                str(final_mp4),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    qa_sheet = job_dir / "qa_contact_sheet.jpg"
    _generate_contact_sheet(final_mp4, qa_sheet)

    # Mirror ready video into ready_to_post/<job_id>.mp4
    cfg.ready_path.mkdir(parents=True, exist_ok=True)
    ready_copy = cfg.ready_path / f"{job.job_id}.mp4"
    shutil.copy2(final_mp4, ready_copy)

    job.output_video_path = str(ready_copy)
    job.qa_contact_sheet_path = str(qa_sheet)

    shutil.rmtree(build_dir, ignore_errors=True)
    return final_mp4, qa_sheet
