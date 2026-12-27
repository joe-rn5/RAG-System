"""Incrementally keep the local PDF index in sync with the archive folder."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import threading
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable


def _course_for_path(relative_path: str) -> str:
    parts = Path(relative_path).parts[:-1]
    if len(parts) >= 2:
        return f"{parts[0]} - {parts[1]}"
    if len(parts) == 1:
        return parts[0]
    return "Uncategorized"


def _clean_text(text: str) -> str:
    text = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", text)
    return re.sub(r"\s+", " ", text).strip()


class ArchiveIndexSync:
    """Poll for stable PDF changes and update only affected course/file groups."""

    def __init__(
        self,
        collection,
        archive_dir: str | Path,
        state_dir: str | Path,
        embed_model: str,
        on_archive_map: Callable[[dict[str, list[str]]], None] | None = None,
        interval_seconds: int = 30,
        collection_lock: threading.RLock | None = None,
    ):
        self.collection = collection
        self.archive_dir = Path(archive_dir).expanduser()
        self.state_dir = Path(state_dir)
        self.embed_model = embed_model
        self.on_archive_map = on_archive_map
        self.interval_seconds = interval_seconds
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.state_dir / "archive_index_manifest.json"
        self._collection_lock = collection_lock or threading.RLock()
        self._state_lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_observed: dict[str, dict[str, int]] | None = None
        self._status = {
            "state": "starting",
            "archive_path": str(self.archive_dir),
            "last_checked": None,
            "last_updated": None,
            "pending_files": 0,
            "indexed_files": 0,
            "last_error": None,
        }

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run, name="archive-index-sync", daemon=True)
        self._thread.start()

    def status(self) -> dict:
        with self._state_lock:
            return dict(self._status)

    def _set_status(self, **updates) -> None:
        with self._state_lock:
            self._status.update(updates)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.sync_once()
            except Exception as error:
                message = str(error)
                print(f"[archive sync] {message}")
                self._set_status(state="error", last_error=message)
            self._stop.wait(self.interval_seconds)

    def _snapshot(self) -> dict[str, dict[str, int]]:
        if not self.archive_dir.is_dir():
            raise FileNotFoundError(f"Archive folder is not available: {self.archive_dir}")
        snapshot: dict[str, dict[str, int]] = {}
        for path in self.archive_dir.rglob("*"):
            if not path.is_file() or path.suffix.lower() != ".pdf":
                continue
            try:
                stat = path.stat()
                relative = path.relative_to(self.archive_dir).as_posix()
                snapshot[relative] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
            except OSError:
                # A file being moved or removed during the scan is picked up on
                # the next pass once the filesystem operation has settled.
                continue
        return snapshot

    def _archive_map(self, snapshot: dict[str, dict[str, int]]) -> dict[str, list[str]]:
        archive_map: dict[str, set[str]] = {}
        for relative_path in snapshot:
            archive_map.setdefault(_course_for_path(relative_path), set()).add(Path(relative_path).name)
        return {course: sorted(files) for course, files in sorted(archive_map.items())}

    def _write_archive_cache(self, snapshot: dict[str, dict[str, int]]) -> None:
        archive_map = self._archive_map(snapshot)
        cache_path = self.state_dir / "archive_file_list.json"
        temporary_path = cache_path.with_suffix(".json.tmp")
        temporary_path.write_text(json.dumps(archive_map, indent=2), encoding="utf-8")
        temporary_path.replace(cache_path)
        if self.on_archive_map:
            self.on_archive_map(archive_map)

    def _load_cached_pairs(self) -> set[tuple[str, str]] | None:
        cache_path = self.state_dir / "archive_file_list.json"
        try:
            archive_map = json.loads(cache_path.read_text(encoding="utf-8"))
            return {
                (course, filename)
                for course, filenames in archive_map.items()
                for filename in filenames
            }
        except FileNotFoundError:
            return None
        except (AttributeError, TypeError, json.JSONDecodeError):
            return None

    def _load_manifest(self) -> dict[str, dict[str, int]] | None:
        try:
            value = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            return value if isinstance(value, dict) else None
        except FileNotFoundError:
            return None

    def _save_manifest(self, manifest: dict[str, dict[str, int]]) -> None:
        temporary_path = self.manifest_path.with_suffix(".json.tmp")
        temporary_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        temporary_path.replace(self.manifest_path)

    def _extract_chunks(self, relative_path: str) -> list[str]:
        try:
            import pymupdf
        except ImportError:
            import fitz as pymupdf

        path = self.archive_dir / relative_path
        chunks: list[str] = []
        with pymupdf.open(path) as document:
            for page in document:
                text = page.get_text("text").strip()
                if len(text) < 20:
                    try:
                        import io
                        import pytesseract
                        from PIL import Image

                        tesseract_path = shutil.which("tesseract")
                        if not tesseract_path:
                            tesseract_path = next(
                                (
                                    str(candidate)
                                    for candidate in (
                                        Path("/opt/homebrew/bin/tesseract"),
                                        Path("/usr/local/bin/tesseract"),
                                    )
                                    if candidate.is_file()
                                ),
                                None,
                            )
                        if not tesseract_path:
                            raise RuntimeError(
                                "Tesseract OCR was not found. Install it or add it to PATH."
                            )
                        pytesseract.pytesseract.tesseract_cmd = tesseract_path
                        image = Image.open(io.BytesIO(page.get_pixmap(dpi=150).tobytes("png")))
                        text = pytesseract.image_to_string(image).strip()
                    except ImportError as error:
                        raise RuntimeError(
                            f"OCR dependencies are missing while reading scanned PDF {path.name}."
                        ) from error
                text = text.encode("utf-8", "ignore").decode("utf-8")
                start = 0
                while start < len(text):
                    chunk = text[start : start + 600]
                    if chunk.strip():
                        chunks.append(chunk)
                    start += 500
        return chunks

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        clean_texts = [_clean_text(text)[:2000] for text in texts]
        request = urllib.request.Request(
            "http://localhost:11434/api/embed",
            data=json.dumps({"model": self.embed_model, "input": clean_texts}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=300) as response:
            body = json.loads(response.read().decode("utf-8"))
        vectors = body.get("embeddings", [])
        if len(vectors) != len(texts):
            raise RuntimeError("Ollama returned a different number of embeddings than inputs.")
        return vectors

    def _index_group(self, course: str, filename: str, paths: list[str]) -> int:
        records: list[tuple[str, str, list[float]]] = []
        for relative_path in paths:
            chunks = self._extract_chunks(relative_path)
            for start in range(0, len(chunks), 32):
                batch = chunks[start : start + 32]
                try:
                    vectors = self._embed_batch(batch)
                except Exception:
                    # Retry individually so one malformed or unusually dense
                    # chunk cannot discard the rest of the file.
                    vectors = []
                    for chunk in batch:
                        vectors.extend(self._embed_batch([chunk]))
                records.extend((relative_path, chunk, vector) for chunk, vector in zip(batch, vectors))

        # Existing indexes only store source and course. Reindexing every file
        # with this pair also handles archives with repeated PDF names safely.
        with self._collection_lock:
            self.collection.delete(where={"$and": [{"source": filename}, {"course": course}]})
            if records:
                ids, documents, metadatas, embeddings = [], [], [], []
                file_chunk_counts: dict[str, int] = {}
                for relative_path, text, vector in records:
                    file_key = hashlib.sha256(relative_path.encode("utf-8")).hexdigest()[:20]
                    chunk_number = file_chunk_counts.get(relative_path, 0)
                    file_chunk_counts[relative_path] = chunk_number + 1
                    ids.append(f"sync_{file_key}_{chunk_number}")
                    documents.append(text)
                    metadatas.append({"source": filename, "course": course, "file_key": relative_path})
                    embeddings.append(vector)
                self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)
        return len(records)

    def sync_once(self) -> None:
        snapshot = self._snapshot()
        manifest = self._load_manifest()
        if manifest is None:
            with self._collection_lock:
                indexed_chunks = self.collection.count()
            if indexed_chunks == 0:
                manifest = {}
            else:
                old_pairs = self._load_cached_pairs()
                if old_pairs is None:
                    # A pre-existing index without its archive cache cannot be
                    # mapped safely to file paths, so adopt the current archive
                    # as the first known baseline.
                    manifest = dict(snapshot)
                else:
                    current_pairs = {
                        (_course_for_path(path), Path(path).name) for path in snapshot
                    }
                    stale_pairs = old_pairs - current_pairs
                    if stale_pairs:
                        with self._collection_lock:
                            for course, filename in stale_pairs:
                                self.collection.delete(
                                    where={"$and": [{"source": filename}, {"course": course}]}
                                )
                    manifest = {
                        path: signature for path, signature in snapshot.items()
                        if (_course_for_path(path), Path(path).name) in old_pairs
                    }
            self._save_manifest(manifest)
        self._write_archive_cache(snapshot)

        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        previous = self._last_observed
        self._last_observed = snapshot
        if previous is None:
            pending = sum(1 for path in set(manifest) | set(snapshot) if manifest.get(path) != snapshot.get(path))
            self._set_status(
                state="watching" if pending == 0 else "checking changes",
                last_checked=now,
                pending_files=pending,
                last_error=None,
            )
            return

        changed_paths = {
            path for path in set(manifest) | set(snapshot)
            if manifest.get(path) != snapshot.get(path)
        }
        stable_paths = {
            path for path in changed_paths
            if (path not in snapshot and path not in previous)
            or (path in snapshot and snapshot.get(path) == previous.get(path))
        }
        unstable_paths = changed_paths - stable_paths
        groups: dict[tuple[str, str], set[str]] = {}
        for relative_path in stable_paths:
            groups.setdefault((_course_for_path(relative_path), Path(relative_path).name), set()).add(relative_path)

        updated = False
        indexed_files = 0
        errors: list[str] = []
        for course, filename in groups:
            pair_paths = {
                path for path in set(manifest) | set(snapshot)
                if _course_for_path(path) == course and Path(path).name == filename
            }
            if pair_paths & unstable_paths:
                continue
            current_paths = sorted(
                path for path in snapshot
                if _course_for_path(path) == course and Path(path).name == filename
            )
            self._set_status(state="syncing", pending_files=len(changed_paths), last_error=None)
            try:
                chunk_count = self._index_group(course, filename, current_paths)
            except Exception as error:
                message = f"{filename}: {error}"
                errors.append(message)
                print(f"[archive sync] {message}")
                continue
            next_manifest = dict(manifest)
            for path in pair_paths:
                next_manifest.pop(path, None)
            for path in current_paths:
                next_manifest[path] = snapshot[path]
            self._save_manifest(next_manifest)
            manifest = next_manifest
            indexed_files += len(current_paths)
            updated = True
            print(f"[archive sync] updated {filename} ({course}): {chunk_count} passages")

        pending = sum(1 for path in set(manifest) | set(snapshot) if manifest.get(path) != snapshot.get(path))
        self._set_status(
            state="error" if errors else ("checking changes" if pending else "watching"),
            last_checked=now,
            last_updated=now if updated else self.status().get("last_updated"),
            pending_files=pending,
            indexed_files=indexed_files if updated else self.status().get("indexed_files", 0),
            last_error="; ".join(errors)[:500] if errors else None,
        )
