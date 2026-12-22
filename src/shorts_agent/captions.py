"""Word-level transcription (faster-whisper) and animated ASS subtitle generation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from shorts_agent.config import AppConfig, CaptionSettings
from shorts_agent.models import RenderJob, ShortTemplate


@dataclass
class WordTiming:
    word: str
    start: float
    end: float


def format_ass_timestamp(seconds: float) -> str:
    """Format seconds into ASS timestamp H:MM:SS.cc (centiseconds)."""
    sec = max(0.0, seconds)
    hours = int(sec // 3600)
    minutes = int((sec % 3600) // 60)
    rem = sec % 60
    whole_sec = int(rem)
    centis = int(round((rem - whole_sec) * 100))
    if centis >= 100:
        whole_sec += 1
        centis = 0
    return f"{hours}:{minutes:02d}:{whole_sec:02d}.{centis:02d}"


def _escape_ass(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def transcribe_words(
    audio_path: Path,
    model_size: str = "tiny",
    language: str | None = None,
) -> list[WordTiming]:
    """Extract word-level timestamps using faster-whisper int8 on CPU (low RAM for M1 8GB)."""
    from faster_whisper import WhisperModel

    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, _ = model.transcribe(
        str(audio_path),
        word_timestamps=True,
        language=language,
        vad_filter=True,
    )
    words: list[WordTiming] = []
    for seg in segments:
        if not seg.words:
            continue
        for w in seg.words:
            cleaned = w.word.strip()
            if cleaned:
                words.append(
                    WordTiming(
                        word=cleaned,
                        start=float(w.start),
                        end=max(float(w.end), float(w.start) + 0.08),
                    )
                )
    return words


def fallback_word_timings(text: str, total_duration: float) -> list[WordTiming]:
    """Deterministic fallback timing when an audio track has no detectable speech."""
    tokens = [t for t in text.replace("\n", " ").split() if t.strip()]
    if not tokens:
        return []
    step = max(0.15, total_duration / len(tokens))
    result: list[WordTiming] = []
    for idx, tok in enumerate(tokens):
        start = idx * step
        end = min(total_duration, (idx + 1) * step)
        result.append(WordTiming(word=tok, start=start, end=max(end, start + 0.1)))
    return result


def build_ass_content(words: list[WordTiming], settings: CaptionSettings) -> str:
    """
    Generate an ASS subtitle file with Shorts-style grouped lines and active-word color pop.
    """
    header = "\n".join(
        [
            "[Script Info]",
            "ScriptType: v4.00+",
            "PlayResX: 1080",
            "PlayResY: 1920",
            "WrapStyle: 2",
            "ScaledBorderAndShadow: yes",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
            "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
            "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
            (
                f"Style: Shorts,{settings.font_name},{settings.font_size},"
                f"{settings.primary_color},{settings.highlight_color},"
                f"{settings.outline_color},&H80000000,-1,0,0,0,100,100,0,0,"
                f"1,6,2,2,60,60,{settings.margin_bottom},1"
            ),
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )

    if not words:
        return header + "\n"

    max_w = max(1, settings.max_words_per_line)
    chunks: list[list[WordTiming]] = [
        words[i : i + max_w] for i in range(0, len(words), max_w)
    ]

    events: list[str] = []
    prev_end = 0.0
    for chunk in chunks:
        for active_idx, active_word in enumerate(chunk):
            start = max(prev_end, active_word.start)
            end = max(start + 0.06, active_word.end)
            prev_end = end

            parts: list[str] = []
            for j, item in enumerate(chunk):
                safe = _escape_ass(item.word.upper())
                if j == active_idx:
                    parts.append(
                        f"{{\\c{settings.highlight_color}\\fscx108\\fscy108}}{safe}"
                        f"{{\\c{settings.primary_color}\\fscx100\\fscy100}}"
                    )
                else:
                    parts.append(safe)

            line_text = " ".join(parts)
            events.append(
                f"Dialogue: 0,{format_ass_timestamp(start)},{format_ass_timestamp(end)},"
                f"Shorts,,0,0,0,,{line_text}"
            )

    return header + "\n" + "\n".join(events) + "\n"


def generate_job_captions(
    cfg: AppConfig,
    job: RenderJob,
    job_dir: Path,
    use_whisper: bool = True,
) -> Path:
    """Generate captions.ass for a job using narration.wav (narrated) or music.wav (music_video)."""
    audio_rel = (
        job.tts.rendered_narration_path
        if job.template == ShortTemplate.NARRATED
        else job.music.rendered_audio_path
    )
    audio_path = (job_dir / audio_rel) if audio_rel else None

    words: list[WordTiming] = []
    if use_whisper and audio_path and audio_path.exists():
        try:
            words = transcribe_words(
                audio_path,
                model_size=cfg.captions.whisper_model,
                language=cfg.tts.language or None,
            )
        except Exception:
            words = []

    if not words:
        fallback_text = (
            job.full_script
            or " ".join(s.narration_segment for s in job.scenes)
            or job.music.lyrics
            or job.topic
        )
        total_dur = max(10.0, sum(s.duration_sec for s in job.scenes) or 30.0)
        words = fallback_word_timings(fallback_text, total_dur)

    ass_content = build_ass_content(words, cfg.captions)
    ass_path = job_dir / "captions.ass"
    ass_path.write_text(ass_content, encoding="utf-8")
    # Also persist structured word timings so Pillow RGBA overlay fallback works without libass
    import json

    timings_path = job_dir / "captions_words.json"
    timings_path.write_text(
        json.dumps(
            [{"word": w.word, "start": w.start, "end": w.end} for w in words],
            indent=2,
        ),
        encoding="utf-8",
    )
    job.captions_ass_path = "captions.ass"
    return ass_path


def _load_caption_font(font_size: int):
    """Load a clean bold TrueType font on macOS/Linux, falling back to Pillow default."""
    from PIL import ImageFont

    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Impact.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, font_size)
            except Exception:
                continue
    return ImageFont.load_default()


def render_caption_overlay_frames(
    timings_json: Path,
    settings: CaptionSettings,
    out_dir: Path,
    width: int = 1080,
    height: int = 1920,
) -> list[tuple[Path, float, float]]:
    """
    Render transparent RGBA PNG caption cards for each active-word timing window.
    Used automatically when FFmpeg is built without libass (e.g. stock Homebrew ffmpeg).
    """
    import json
    from PIL import Image, ImageDraw

    raw = json.loads(timings_json.read_text(encoding="utf-8"))
    words = [WordTiming(w["word"], float(w["start"]), float(w["end"])) for w in raw]
    if not words:
        return []

    out_dir.mkdir(parents=True, exist_ok=True)
    font = _load_caption_font(settings.font_size)
    max_w = max(1, settings.max_words_per_line)
    chunks = [words[i : i + max_w] for i in range(0, len(words), max_w)]

    overlays: list[tuple[Path, float, float]] = []
    prev_end = 0.0
    frame_idx = 0

    for chunk in chunks:
        tokens = [w.word.upper() for w in chunk]
        for active_idx, active_word in enumerate(chunk):
            start = max(prev_end, active_word.start)
            end = max(start + 0.06, active_word.end)
            prev_end = end
            frame_idx += 1

            img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            draw = ImageDraw.Draw(img)

            # Measure each token to center the whole line cleanly
            space_w = draw.textlength(" ", font=font)
            token_widths = [draw.textlength(t, font=font) for t in tokens]
            total_w = sum(token_widths) + space_w * max(0, len(tokens) - 1)
            cursor_x = max(40.0, (width - total_w) / 2.0)
            y = height - settings.margin_bottom - settings.font_size

            for j, tok in enumerate(tokens):
                fill = (255, 215, 0, 255) if j == active_idx else (255, 255, 255, 255)
                draw.text(
                    (cursor_x, y),
                    tok,
                    font=font,
                    fill=fill,
                    stroke_width=6,
                    stroke_fill=(0, 0, 0, 255),
                )
                cursor_x += token_widths[j] + space_w

            png_path = out_dir / f"cap_{frame_idx:04d}.png"
            img.save(png_path, format="PNG")
            overlays.append((png_path, start, end))

    return overlays

