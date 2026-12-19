"""Background ingestion service for YouTube playlists and videos.

Manages background workers to list, download, transcribe, chunk, and index videos
asynchronously with real-time status and progress tracking for the web UI.
"""

from __future__ import annotations

import datetime
import threading
import uuid
from dataclasses import asdict, dataclass, field
from queue import Empty, Queue
from typing import Any

from ytrag.chunk import chunk_segments
from ytrag.index import indexed_video_ids, upsert_chunks
from ytrag.models import Video
from ytrag.playlist import list_playlist
from ytrag.transcribe import (
    load_transcript,
    segments_from_transcript,
    transcribe,
)


@dataclass
class IngestJob:
    job_id: str
    url: str
    limit: int = 0
    status: str = "queued"  # queued | running | completed | failed
    total_videos: int = 0
    processed_videos: int = 0
    current_video_title: str = ""
    current_stage: str = "queued"  # queued | listing | downloading | transcribing | chunking | indexing | done
    chunks_indexed: int = 0
    duplicates_skipped: int = 0
    error: str | None = None
    created_at: str = field(
        default_factory=lambda: datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )
    logs: list[str] = field(default_factory=list)

    def log(self, message: str) -> None:
        stamp = datetime.datetime.now().strftime("%H:%M:%S")
        self.logs.append(f"[{stamp}] {message}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class IngestManager:
    """Singleton manager controlling a sequential background ingestion worker."""

    def __init__(self) -> None:
        self.jobs: dict[str, IngestJob] = {}
        self.queue: Queue[str] = Queue()
        self._lock = threading.Lock()
        self._worker_thread: threading.Thread | None = None
        self._start_worker()

    def _start_worker(self) -> None:
        if self._worker_thread is None or not self._worker_thread.is_alive():
            self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
            self._worker_thread.start()

    def submit(self, url: str, limit: int = 0) -> IngestJob:
        job_id = str(uuid.uuid4())[:8]
        job = IngestJob(job_id=job_id, url=url.strip(), limit=limit)
        job.log(f"Job registered for URL: {url}")
        with self._lock:
            self.jobs[job_id] = job
        self.queue.put(job_id)
        self._start_worker()
        return job

    def get_job(self, job_id: str) -> IngestJob | None:
        with self._lock:
            return self.jobs.get(job_id)

    def list_jobs(self, max_jobs: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            # Return most recent jobs first
            jobs = list(self.jobs.values())
        return [j.to_dict() for j in reversed(jobs[-max_jobs:])]

    def _worker_loop(self) -> None:
        while True:
            try:
                job_id = self.queue.get(timeout=2.0)
            except Empty:
                continue

            job = self.get_job(job_id)
            if not job:
                self.queue.task_done()
                continue

            try:
                self._execute_job(job)
            except Exception as exc:
                job.status = "failed"
                job.error = str(exc)
                job.current_stage = "error"
                job.log(f"Fatal error: {exc}")
            finally:
                self.queue.task_done()

    def _execute_job(self, job: IngestJob) -> None:
        job.status = "running"
        job.current_stage = "listing"
        job.log(f"Listing videos from {job.url}...")

        try:
            videos = list_playlist(job.url)
        except Exception as exc:
            raise RuntimeError(f"Could not retrieve playlist or video info: {exc}") from exc

        if not videos:
            raise RuntimeError("No videos found at that URL.")

        if job.limit > 0:
            videos = videos[: job.limit]

        job.total_videos = len(videos)
        job.log(f"Found {len(videos)} video(s) to process.")

        try:
            already_indexed = indexed_video_ids()
        except Exception:
            already_indexed = set()

        for idx, video in enumerate(videos, start=1):
            job.current_video_title = video.title
            job.log(f"Processing ({idx}/{len(videos)}): {video.title}")

            if video.video_id in already_indexed:
                job.duplicates_skipped += 1
                job.processed_videos += 1
                job.log(f"  • ⏭️ Duplicate skipped: '{video.title}' ({video.video_id}) is already ingested in vector index.")
                continue

            cached = load_transcript(video.video_id)

            try:
                # Transcription step
                if cached is not None:
                    job.log(f"  • Using cached transcript for '{video.title}'")
                    segments = segments_from_transcript(cached)
                    video.title = cached.get("title") or video.title
                else:
                    job.current_stage = "transcribing"
                    job.log(f"  • Getting transcript for {video.video_id} (YouTube captions [5 retries], Whisper fallback [4 retries])...")
                    segments = transcribe(video, force=False, keep_audio=False)
                    job.log(f"  • Transcript acquired: {len(segments)} segments extracted.")

                # Chunking step
                job.current_stage = "chunking"
                chunks = chunk_segments(video, segments)
                job.log(f"  • Generated {len(chunks)} time-window chunks.")

                # Indexing step
                if chunks:
                    job.current_stage = "indexing"
                    job.log(f"  • Upserting {len(chunks)} chunks into vector index...")
                    upsert_chunks(chunks)
                    job.chunks_indexed += len(chunks)
                    already_indexed.add(video.video_id)

                job.processed_videos += 1
                job.log(f"  • Finished processing {video.title}")

            except Exception as exc:
                job.log(f"  • ⚠️ Video '{video.title}' failed after 4 retries ({type(exc).__name__}: {exc}). Skipping video.")
                job.processed_videos += 1
                continue

        job.status = "completed"
        job.current_stage = "done"
        job.current_video_title = ""
        summary_msg = f"Ingestion job complete! Indexed {job.chunks_indexed} new chunks across {job.processed_videos - job.duplicates_skipped} new video(s)."
        if job.duplicates_skipped > 0:
            summary_msg += f" ({job.duplicates_skipped} duplicate video(s) skipped)."
        job.log(summary_msg)


# Module-level singleton
ingest_manager = IngestManager()
