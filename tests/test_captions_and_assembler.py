"""End-to-end FFmpeg assembly & animated ASS caption tests (narrated & music_video)."""

from pathlib import Path
import subprocess

from shorts_agent.assembler import assemble_short, probe_media
from shorts_agent.captions import (
    WordTiming,
    build_ass_content,
    format_ass_timestamp,
    generate_job_captions,
)
from shorts_agent.config import AppConfig, CaptionSettings
from shorts_agent.models import (
    MusicSpec,
    RenderJob,
    SceneSpec,
    ShortTemplate,
    TTSConfigSpec,
)


def _make_dummy_clip(path: Path, color: str, duration: float = 3.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s=576x1024:d={duration}:r=24",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _make_dummy_wav(path: Path, freq: int, duration: float = 6.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={freq}:duration={duration}",
            "-ar",
            "48000",
            "-ac",
            "1",
            str(path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def test_ass_caption_generation_and_timestamps() -> None:
    assert format_ass_timestamp(0.0) == "0:00:00.00"
    assert format_ass_timestamp(65.25) == "0:01:05.25"

    words = [
        WordTiming("Hello", 0.0, 0.4),
        WordTiming("from", 0.4, 0.8),
        WordTiming("Shorts", 0.8, 1.3),
        WordTiming("Factory", 1.3, 1.8),
    ]
    ass = build_ass_content(words, CaptionSettings(max_words_per_line=2))
    assert "[V4+ Styles]" in ass
    assert "Dialogue: 0,0:00:00.00,0:00:00.40,Shorts" in ass
    assert "HELLO" in ass and "FACTORY" in ass


def test_assemble_narrated_short_end_to_end(tmp_path: Path) -> None:
    cfg = AppConfig(project_root=tmp_path)
    cfg.ensure_dirs()
    job_dir = cfg.jobs_path / "narrated_test"
    job_dir.mkdir(parents=True)

    _make_dummy_clip(job_dir / "clips" / "scene_01.mp4", "navy", duration=3.0)
    _make_dummy_clip(job_dir / "clips" / "scene_02.mp4", "teal", duration=3.0)
    _make_dummy_wav(job_dir / "audio" / "narration.wav", freq=440, duration=6.0)
    _make_dummy_wav(job_dir / "audio" / "music.wav", freq=220, duration=8.0)

    job = RenderJob(
        job_id="narrated_test",
        topic="Space facts narrated test",
        template=ShortTemplate.NARRATED,
        full_script="Neutron stars spin seven hundred times per second in deep space.",
        scenes=[
            SceneSpec(
                scene_id="scene_01",
                duration_sec=3.0,
                visual_prompt="Glowing star",
                rendered_clip_path="clips/scene_01.mp4",
            ),
            SceneSpec(
                scene_id="scene_02",
                duration_sec=3.0,
                visual_prompt="Cosmic dust",
                rendered_clip_path="clips/scene_02.mp4",
            ),
        ],
        tts=TTSConfigSpec(rendered_narration_path="audio/narration.wav"),
        music=MusicSpec(mode="instrumental", rendered_audio_path="audio/music.wav"),
    )

    ass_path = generate_job_captions(cfg, job, job_dir, use_whisper=False)
    assert ass_path.exists()

    final_mp4, qa_sheet = assemble_short(cfg, job, job_dir)
    assert final_mp4.exists()
    assert qa_sheet.exists()
    assert Path(job.output_video_path or "").exists()

    meta = probe_media(final_mp4)
    v_streams = [s for s in meta["streams"] if s["codec_type"] == "video"]
    a_streams = [s for s in meta["streams"] if s["codec_type"] == "audio"]
    assert len(v_streams) == 1
    assert len(a_streams) == 1
    assert int(v_streams[0]["width"]) == 1080
    assert int(v_streams[0]["height"]) == 1920
    assert 5.5 <= float(meta["format"]["duration"]) <= 6.5


def test_assemble_music_video_short_end_to_end(tmp_path: Path) -> None:
    cfg = AppConfig(project_root=tmp_path)
    cfg.ensure_dirs()
    job_dir = cfg.jobs_path / "mv_test"
    job_dir.mkdir(parents=True)

    _make_dummy_clip(job_dir / "clips" / "scene_01.mp4", "purple", duration=3.0)
    _make_dummy_clip(job_dir / "clips" / "scene_02.mp4", "crimson", duration=3.0)
    _make_dummy_wav(job_dir / "audio" / "music.wav", freq=330, duration=6.5)

    job = RenderJob(
        job_id="mv_test",
        topic="Synthwave sunrise music video",
        template=ShortTemplate.MUSIC_VIDEO,
        scenes=[
            SceneSpec(
                scene_id="scene_01",
                duration_sec=3.0,
                visual_prompt="Neon skyline",
                rendered_clip_path="clips/scene_01.mp4",
                audio_reactive=True,
            ),
            SceneSpec(
                scene_id="scene_02",
                duration_sec=3.0,
                visual_prompt="Highway headlights",
                rendered_clip_path="clips/scene_02.mp4",
                audio_reactive=True,
            ),
        ],
        music=MusicSpec(
            mode="vocal_song",
            lyrics="Driving through the midnight glow chasing neon lights",
            rendered_audio_path="audio/music.wav",
        ),
    )

    generate_job_captions(cfg, job, job_dir, use_whisper=False)
    final_mp4, qa_sheet = assemble_short(cfg, job, job_dir)
    assert final_mp4.exists()
    assert qa_sheet.exists()
    meta = probe_media(final_mp4)
    v_stream = next(s for s in meta["streams"] if s["codec_type"] == "video")
    assert int(v_stream["width"]) == 1080
    assert int(v_stream["height"]) == 1920
