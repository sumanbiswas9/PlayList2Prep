"""Audio -> Segment[], cached to JSON.

The cache check at the top of transcribe() is the single most important line
in this codebase. Re-transcribing a 40-video playlist by accident costs hours.
"""

import json
import os
import time
from pathlib import Path

from ytrag.config import (
    TRANSCRIPT_DIR,
    USE_YOUTUBE_TRANSCRIPT_API,
    WHISPER_BATCH,
    WHISPER_BEAM,
    WHISPER_COMPUTE,
    WHISPER_DEVICE,
    WHISPER_LANG,
    WHISPER_MODEL,
)
from ytrag.models import Segment, Video
from ytrag.playlist import delete_audio, download_audio
from ytrag.util import with_retry

# Loading large-v3 takes a while, so keep one instance per (model, device).
_MODEL_CACHE: dict[tuple, object] = {}


def _resolve_device() -> tuple[str, str]:
    """Pick device and compute type, preferring CUDA when it actually works."""
    device = WHISPER_DEVICE
    if device == "auto":
        try:
            import ctranslate2

            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        except Exception:
            device = "cpu"

    compute = WHISPER_COMPUTE or ("float16" if device == "cuda" else "int8")
    return device, compute


def get_model(model_name: str = WHISPER_MODEL):
    """Load (and cache) a faster-whisper model, falling back to CPU if CUDA fails.

    A GPU newer than the shipped ctranslate2 build will load and then fail at
    the first inference, so the fallback here is deliberately broad.
    """
    from faster_whisper import WhisperModel

    device, compute = _resolve_device()
    key = (model_name, device, compute)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    try:
        model = WhisperModel(model_name, device=device, compute_type=compute)
    except Exception as exc:
        if device == "cpu":
            raise
        print(f"[transcribe] CUDA unavailable ({exc}); falling back to CPU int8.")
        device, compute = "cpu", "int8"
        key = (model_name, device, compute)
        model = WhisperModel(model_name, device=device, compute_type=compute)

    _MODEL_CACHE[key] = model
    return model


def get_batched_model(model_name: str = WHISPER_MODEL):
    """Wrap the model in faster-whisper's batched pipeline.

    Same weights, same output quality — it just feeds several VAD-detected
    speech regions through the encoder at once instead of one at a time.
    """
    from faster_whisper import BatchedInferencePipeline

    model = get_model(model_name)
    key = ("batched", id(model))
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = BatchedInferencePipeline(model=model)
    return _MODEL_CACHE[key]


def run_whisper(audio_path: str, language: str, model_name: str = WHISPER_MODEL):
    """Transcribe one audio file. Returns (segment_iterator, info).

    vad_filter drops silence outright, and condition_on_previous_text=False
    stops Whisper's loop hallucination — on a long pause or a music sting it
    otherwise repeats the previous phrase over and over. The batched pipeline
    treats each speech region independently, so it never conditions on
    previous text in the first place.
    """
    if WHISPER_BATCH > 0:
        try:
            return get_batched_model(model_name).transcribe(
                audio_path,
                language=language,
                beam_size=WHISPER_BEAM,
                batch_size=WHISPER_BATCH,
                vad_filter=True,
            )
        except (ImportError, AttributeError, TypeError) as exc:
            # Only fall back when this build of faster-whisper genuinely can't
            # batch. Catching more than that would silently drop a long run to
            # the sequential path — four times slower — on a transient error,
            # with nothing in the output to say why it suddenly crawled.
            print(f"[transcribe] batched pipeline unavailable ({exc}); using sequential.")

    return get_model(model_name).transcribe(
        audio_path,
        language=language,
        beam_size=WHISPER_BEAM,
        condition_on_previous_text=False,
        vad_filter=True,
    )


def transcript_path(video_id: str, directory: Path | None = None) -> Path:
    return (directory or TRANSCRIPT_DIR) / f"{video_id}.json"


def load_transcript(video_id: str, directory: Path | None = None) -> dict | None:
    """Return the cached transcript dict, or None if absent/corrupt."""
    path = transcript_path(video_id, directory)
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(data, dict) or "segments" not in data:
        return None
    return data


def cached_video_ids(directory: Path | None = None) -> list[str]:
    return sorted(p.stem for p in (directory or TRANSCRIPT_DIR).glob("*.json"))


def segments_from_transcript(data: dict) -> list[Segment]:
    return [
        Segment(start=float(s["start"]), end=float(s["end"]), text=s["text"])
        for s in data.get("segments", [])
    ]


def _write_transcript(video: Video, language: str, model_name: str, segments: list[Segment]) -> None:
    """Write atomically.

    A Ctrl-C part way through a plain write leaves a truncated JSON file that
    the cache check then trusts forever. Temp file + os.replace makes the
    transcript either fully there or not there at all.
    """
    payload = {
        "video_id": video.video_id,
        "title": video.title,
        "language": language,
        "model": model_name,
        "duration": video.duration,
        "segments": [{"start": s.start, "end": s.end, "text": s.text} for s in segments],
    }
    final = transcript_path(video.video_id)
    tmp = final.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    os.replace(tmp, final)


def fetch_youtube_transcript(
    video: Video, language: str | None = None
) -> tuple[list[Segment], str] | None:
    """Attempt to fetch existing subtitles using youtube-transcript-api.

    Retries up to 5 times on transient errors with exponential delay before falling back.
    Returns (segments, language_code) if successful, or None on failure/unavailability.
    """
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError:
        print("[transcribe] youtube-transcript-api not installed; using Whisper.")
        return None

    try:
        from youtube_transcript_api._errors import NoTranscriptFound, TranscriptsDisabled
        non_retryable = (NoTranscriptFound, TranscriptsDisabled)
    except Exception:
        non_retryable = ()

    # Prioritize user's configured language, then common bilingual variants
    lang_pref = [language] if language else []
    for fallback in ["en", "hi", "en-IN", "en-US", "en-GB"]:
        if fallback not in lang_pref:
            lang_pref.append(fallback)

    def _fetch_snippets():
        api = YouTubeTranscriptApi()
        transcript_list = api.list(video.video_id)

        target = None
        try:
            target = transcript_list.find_transcript(lang_pref)
        except Exception:
            # If preferred language is not found, take whatever transcript is available
            for t in transcript_list:
                target = t
                break

        if target is None:
            return None

        fetched = target.fetch()
        segments: list[Segment] = []
        for s in fetched:
            text = (getattr(s, "text", "") or "").strip()
            if not text:
                continue
            start = float(getattr(s, "start", 0.0))
            duration = float(getattr(s, "duration", 0.0))
            end = start + max(0.1, duration)
            segments.append(Segment(start=start, end=end, text=text))

        if segments:
            return segments, target.language_code
        return None

    # Retry up to 5 times with exponential backoff delay before falling back to Whisper
    for attempt in range(1, 6):
        try:
            result = _fetch_snippets()
            if result:
                segments, lang_code = result
                print(
                    f"[transcribe] Fetched {len(segments)} segments from YouTube captions "
                    f"({lang_code}) for {video.video_id}."
                )
                return segments, lang_code
            return None
        except non_retryable as exc:
            # Definitive: video has no captions, skip retries and fall back immediately
            print(
                f"[transcribe] No captions on YouTube for {video.video_id} "
                f"({type(exc).__name__}); falling back to Whisper."
            )
            return None
        except Exception as exc:
            if attempt < 5:
                delay = 2.0 * (2 ** (attempt - 1))
                print(
                    f"[transcribe] YouTube captions attempt {attempt}/5 failed for "
                    f"{video.video_id} ({type(exc).__name__}: {str(exc)[:60]}); retrying in {delay:.1f}s..."
                )
                time.sleep(delay)
            else:
                print(
                    f"[transcribe] YouTube captions failed after 5 attempts for {video.video_id} "
                    f"({type(exc).__name__}: {str(exc)[:60]}); falling back to Whisper."
                )
                return None

    return None


def transcribe(
    video: Video,
    force: bool = False,
    language: str | None = None,
    model_name: str = WHISPER_MODEL,
    keep_audio: bool = False,
    use_youtube_api: bool = True,
) -> list[Segment]:
    """Transcribe a video, using the cached transcript when one exists.

    1. Defaults to fetching existing YouTube captions with up to 5 retries.
    2. Falls back to audio download + faster-whisper with up to 4 retries.
    """
    language = language or WHISPER_LANG

    if not force:
        cached = load_transcript(video.video_id)
        if cached is not None:
            return segments_from_transcript(cached)

    # Primary path: instant YouTube captions (retries up to 5 times on transient errors)
    if use_youtube_api and USE_YOUTUBE_TRANSCRIPT_API:
        yt_result = fetch_youtube_transcript(video, language)
        if yt_result:
            segments, lang_code = yt_result
            if not video.duration and segments:
                video.duration = int(segments[-1].end)
            _write_transcript(video, lang_code, "youtube-transcript-api", segments)
            return segments

    # Fallback path: download audio + faster-whisper (retries up to 4 times)
    def _run_whisper_step():
        audio_path = download_audio(video, force=force)
        raw_segments, info = run_whisper(str(audio_path), language, model_name)
        segments = [
            Segment(start=float(s.start), end=float(s.end), text=s.text.strip())
            for s in raw_segments
            if s.text and s.text.strip()
        ]
        if not segments:
            raise RuntimeError(f"Whisper produced 0 segments for {video.video_id}")
        return segments, info

    try:
        segments, info = with_retry(
            _run_whisper_step,
            attempts=4,
            base_delay=3.0,
            label=f"whisper transcription {video.video_id}",
        )
    finally:
        if not keep_audio:
            delete_audio(video.video_id)

    if not video.duration and getattr(info, "duration", None):
        video.duration = int(info.duration)

    _write_transcript(video, language, model_name, segments)
    return segments
