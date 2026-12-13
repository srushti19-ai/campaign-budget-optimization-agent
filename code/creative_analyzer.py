"""Reusable, cached creative-analysis pipeline for images, videos, and ad copy."""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Protocol

from db_loader import DatasetStore
from models import AdRecord


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".webm"}


@dataclass(frozen=True)
class CreativeAnalysisRecord:
    """Structured creative analysis output for a single media asset."""

    media_path: str
    media_type: str  # 'image', 'video', 'unknown'
    status: str  # 'ok', 'missing', 'invalid'
    sha256: Optional[str]
    file_size_bytes: Optional[int]
    width: Optional[int]
    height: Optional[int]
    aspect_ratio: Optional[str]
    duration_sec: Optional[float]
    analysis_source: str  # 'local_metadata_only', 'local_vision', 'vision_api', 'mock'
    visual_summary: str
    spatial_regions: dict[str, str] = field(default_factory=dict)
    detected_text_or_offers: tuple[str, ...] = ()
    video_scenes: tuple[dict[str, Any], ...] = ()
    creative_tags: tuple[str, ...] = ()
    ocr_text: str = ""
    ocr_status: str = "not_run"  # 'ok', 'empty', 'error', 'unavailable', 'not_run'
    quality_metrics: dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CreativeAnalysisRecord":
        return cls(
            media_path=data["media_path"],
            media_type=data["media_type"],
            status=data["status"],
            sha256=data.get("sha256"),
            file_size_bytes=data.get("file_size_bytes"),
            width=data.get("width"),
            height=data.get("height"),
            aspect_ratio=data.get("aspect_ratio"),
            duration_sec=data.get("duration_sec"),
            analysis_source=data.get("analysis_source", "local_metadata_only"),
            visual_summary=data.get("visual_summary", ""),
            spatial_regions=dict(data.get("spatial_regions") or {}),
            detected_text_or_offers=tuple(data.get("detected_text_or_offers") or ()),
            video_scenes=tuple(data.get("video_scenes") or ()),
            creative_tags=tuple(data.get("creative_tags") or ()),
            ocr_text=data.get("ocr_text", ""),
            ocr_status=data.get("ocr_status", "not_run"),
            quality_metrics=dict(data.get("quality_metrics") or {}),
            error=data.get("error"),
        )


@dataclass(frozen=True)
class AdCreativeProfile:
    """Complete creative profile for one ad_id combining copy, CTA, and media records."""

    ad_id: str
    campaign_id: str
    brand: str
    ad_source: str
    ad_copy: str
    cta: str
    media_records: tuple[CreativeAnalysisRecord, ...]
    is_text_only: bool


class CreativeVisionBackend(Protocol):
    """Protocol for pluggable local, mock, or paid vision API backends."""

    backend_name: str

    def analyze(
        self,
        full_path: Path,
        rel_path: str,
        media_type: str,
        base_record: CreativeAnalysisRecord,
    ) -> CreativeAnalysisRecord:
        """Enrich base_record with visual/multimodal understanding."""
        ...


class LocalMetadataBackend:
    """Zero-cost deterministic backend using local file headers and filename cues."""

    backend_name = "local_metadata_only"

    def analyze(
        self,
        full_path: Path,
        rel_path: str,
        media_type: str,
        base_record: CreativeAnalysisRecord,
    ) -> CreativeAnalysisRecord:
        slug_words = Path(rel_path).stem.replace("-", " ").split()
        tags = tuple(w for w in slug_words if not (w.isdigit() and len(w) > 4))
        dims = f"{base_record.width}x{base_record.height}" if base_record.width and base_record.height else "unknown dimensions"
        if media_type == "video":
            dur = f"{base_record.duration_sec}s" if base_record.duration_sec is not None else "unknown duration"
            summary = f"Local MP4 metadata ({dims}, {dur}); visual scene inspection not run."
        else:
            summary = f"Local image metadata ({dims}); visual detail inspection not run."
        return CreativeAnalysisRecord(
            media_path=base_record.media_path,
            media_type=base_record.media_type,
            status=base_record.status,
            sha256=base_record.sha256,
            file_size_bytes=base_record.file_size_bytes,
            width=base_record.width,
            height=base_record.height,
            aspect_ratio=base_record.aspect_ratio,
            duration_sec=base_record.duration_sec,
            analysis_source=self.backend_name,
            visual_summary=summary,
            spatial_regions=base_record.spatial_regions,
            detected_text_or_offers=base_record.detected_text_or_offers,
            video_scenes=base_record.video_scenes,
            creative_tags=tags,
            ocr_text="",
            ocr_status="not_run",
            quality_metrics=base_record.quality_metrics,
            error=base_record.error,
        )


def _derive_quality_label(
    brightness: Optional[float],
    contrast: Optional[float],
    edge_density: Optional[float],
) -> str:
    if brightness is None:
        return "unknown"
    if brightness < 55:
        return "dark_low_luminance"
    if contrast is not None and contrast < 25:
        return "low_contrast"
    if edge_density is not None and edge_density >= 0.22:
        return "sharp_text_or_graphic_rich"
    return "normal_balanced"


def _orientation_tag(width: Optional[int], height: Optional[int]) -> str:
    if not width or not height:
        return "unknown_orientation"
    if height > width:
        return "portrait"
    if width > height:
        return "landscape"
    return "square"


def _build_local_vision_record(
    base_record: CreativeAnalysisRecord,
    raw: dict[str, Any],
) -> CreativeAnalysisRecord:
    """Convert raw Windows helper JSON into a strictly grounded CreativeAnalysisRecord."""
    if raw.get("status") == "invalid":
        return CreativeAnalysisRecord(
            media_path=base_record.media_path,
            media_type=base_record.media_type,
            status="invalid",
            sha256=base_record.sha256,
            file_size_bytes=base_record.file_size_bytes,
            width=base_record.width,
            height=base_record.height,
            aspect_ratio=base_record.aspect_ratio,
            duration_sec=base_record.duration_sec,
            analysis_source="local_vision",
            visual_summary="",
            ocr_text="",
            ocr_status="error",
            error=raw.get("error") or "Local visual decoder failed.",
        )

    width = raw.get("width") or base_record.width
    height = raw.get("height") or base_record.height
    brightness = raw.get("brightness_mean")
    contrast = raw.get("contrast_std")
    edge_density = raw.get("edge_density")
    saturation = raw.get("saturation_mean")
    dom_tone = raw.get("dominant_tone")
    ocr_text = (raw.get("ocr_text") or "").strip()
    ocr_status = raw.get("ocr_status") or ("ok" if ocr_text else "empty")
    ocr_error = raw.get("ocr_error")
    spatial = {str(k): str(v) for k, v in (raw.get("spatial_regions") or {}).items() if str(v).strip()}
    scenes = tuple(raw.get("video_scenes") or ())

    orient = _orientation_tag(width, height)
    qlabel = _derive_quality_label(brightness, contrast, edge_density)
    quality: dict[str, Any] = {
        "orientation": orient,
        "quality_label": qlabel,
    }
    if brightness is not None:
        quality["brightness_mean"] = brightness
    if contrast is not None:
        quality["contrast_std"] = contrast
    if edge_density is not None:
        quality["edge_density"] = edge_density
    if saturation is not None:
        quality["saturation_mean"] = saturation
    if dom_tone is not None:
        quality["dominant_tone"] = dom_tone

    tags: list[str] = [f"{orient}_{base_record.media_type}", qlabel]
    if dom_tone:
        tags.append(str(dom_tone))
    if ocr_text:
        tags.append("ocr_text_detected")
    if spatial.get("bottom_25_pct_ocr"):
        tags.append("bottom_region_text_present")
    if spatial.get("top_75_pct_ocr"):
        tags.append("top_region_text_present")

    detected_offers: list[str] = []
    if ocr_text:
        detected_offers.append(ocr_text)

    if base_record.media_type == "video":
        scene_changes = [s["timestamp_sec"] for s in scenes if s.get("is_scene_change")]
        if len(scene_changes) > 1:
            tags.append("multi_scene_cuts")
        quality["sampled_frames"] = len(scenes)
        quality["scene_change_timestamps_sec"] = scene_changes
        dur = f"{base_record.duration_sec}s" if base_record.duration_sec is not None else "unknown duration"
        sc_desc = f"{len(scenes)} sampled frames, {len(scene_changes)} scene cuts ({scene_changes})"
        ocr_desc = f"OCR text: '{ocr_text[:120]}'" if ocr_text else f"OCR: {ocr_status}"
        summary = f"Decoded MP4 video ({width}x{height}, {dur}, {orient}, avg_luma={brightness}): {sc_desc}; {ocr_desc}."
    else:
        ocr_desc = f"OCR text: '{ocr_text[:140]}'" if ocr_text else f"OCR: {ocr_status}"
        summary = (
            f"Decoded {orient} image ({width}x{height}, tone={dom_tone}, luma={brightness}, "
            f"contrast={contrast}, edge_density={edge_density}); {ocr_desc}."
        )

    return CreativeAnalysisRecord(
        media_path=base_record.media_path,
        media_type=base_record.media_type,
        status="ok",
        sha256=base_record.sha256,
        file_size_bytes=base_record.file_size_bytes,
        width=width,
        height=height,
        aspect_ratio=_format_aspect_ratio(width, height) or base_record.aspect_ratio,
        duration_sec=base_record.duration_sec,
        analysis_source="local_vision",
        visual_summary=summary,
        spatial_regions=spatial,
        detected_text_or_offers=tuple(detected_offers),
        video_scenes=scenes,
        creative_tags=tuple(dict.fromkeys(tags)),
        ocr_text=ocr_text,
        ocr_status=ocr_status,
        quality_metrics=quality,
        error=ocr_error,
    )


class WindowsLocalVisionBackend:
    """Zero-cost local image/OCR/video backend via Windows .NET + WinRT OCR + Media Foundation."""

    backend_name = "local_vision"

    def __init__(self, helper_path: Optional[Path] = None, timeout_sec: int = 120) -> None:
        self.helper_path = helper_path or (Path(__file__).resolve().parent / "local_vision_helper.ps1")
        self.timeout_sec = timeout_sec

    def _run_helper(self, full_paths: list[Path]) -> dict[str, dict[str, Any]]:
        if not full_paths:
            return {}
        if sys.platform != "win32" or not self.helper_path.exists():
            raise RuntimeError("Windows local vision helper is unavailable on this platform.")

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", encoding="utf-8", delete=False
        ) as tf:
            json.dump([str(p.resolve()) for p in full_paths], tf)
            tmp_json = Path(tf.name)

        try:
            proc = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(self.helper_path),
                    "-InputJson",
                    str(tmp_json),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=self.timeout_sec,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"local_vision_helper failed: {proc.stderr.strip() or proc.stdout.strip()}")
            stdout = proc.stdout.strip()
            if not stdout:
                return {}
            parsed = json.loads(stdout)
            if isinstance(parsed, dict):
                parsed = [parsed]
            return {str(Path(item["path"]).resolve()): item for item in parsed}
        finally:
            tmp_json.unlink(missing_ok=True)

    def analyze(
        self,
        full_path: Path,
        rel_path: str,
        media_type: str,
        base_record: CreativeAnalysisRecord,
    ) -> CreativeAnalysisRecord:
        res_map = self._run_helper([full_path])
        raw = res_map.get(str(full_path.resolve()))
        if raw is None:
            return CreativeAnalysisRecord(
                **{**base_record.to_dict(), "analysis_source": self.backend_name, "ocr_status": "error", "error": "No helper output returned."}
            )
        return _build_local_vision_record(base_record, raw)

    def analyze_batch(
        self,
        items: list[tuple[Path, CreativeAnalysisRecord]],
        chunk_size: int = 8,
    ) -> dict[str, CreativeAnalysisRecord]:
        """Batch-analyze media files in chunked PowerShell invocations to avoid timeouts."""
        out: dict[str, CreativeAnalysisRecord] = {}
        for i in range(0, len(items), chunk_size):
            chunk = items[i : i + chunk_size]
            res_map = self._run_helper([fp for fp, _ in chunk])
            for fp, base in chunk:
                raw = res_map.get(str(fp.resolve()))
                if raw is None:
                    out[base.media_path] = CreativeAnalysisRecord(
                        **{**base.to_dict(), "analysis_source": self.backend_name, "ocr_status": "error", "error": "Missing batch output."}
                    )
                else:
                    out[base.media_path] = _build_local_vision_record(base, raw)
        return out


class PaidVisionAPIGateError(PermissionError):
    """Raised if a paid vision backend is invoked without explicit user approval."""


class GeminiVisionBackend:
    """Placeholder vision API backend strictly gated behind allow_paid_api=True."""

    backend_name = "vision_api"

    def __init__(self, allow_paid_api: bool = False, model: str = "gemini-2.5-flash-lite") -> None:
        self.allow_paid_api = allow_paid_api
        self.model = model

    def analyze(
        self,
        full_path: Path,
        rel_path: str,
        media_type: str,
        base_record: CreativeAnalysisRecord,
    ) -> CreativeAnalysisRecord:
        if not self.allow_paid_api:
            raise PaidVisionAPIGateError(
                "Paid vision API calls are disabled until explicitly approved by the user."
            )
        raise NotImplementedError("Enable and configure google-genai client after user approval.")


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a local media file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _format_aspect_ratio(width: Optional[int], height: Optional[int]) -> Optional[str]:
    if not width or not height:
        return None
    g = math.gcd(width, height)
    return f"{width // g}:{height // g}"


def parse_jpeg_dimensions(data: bytes) -> tuple[Optional[int], Optional[int], Optional[str]]:
    """Parse (width, height, error) from JPEG SOF markers."""
    if len(data) < 4 or data[0:2] != b"\xff\xd8":
        return None, None, "Invalid JPEG header (missing SOI marker)."
    i = 2
    while i + 9 < len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xC0, 0xC1, 0xC2, 0xC3):
            height, width = struct.unpack(">HH", data[i + 5 : i + 9])
            if width <= 0 or height <= 0:
                return None, None, "Invalid JPEG dimensions."
            return width, height, None
        if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
            i += 2
        else:
            if i + 4 > len(data):
                break
            seg_len = struct.unpack(">H", data[i + 2 : i + 4])[0]
            if seg_len < 2:
                return None, None, "Corrupted JPEG segment length."
            i += 2 + seg_len
    return None, None, "JPEG SOF dimension marker not found."


def parse_png_dimensions(data: bytes) -> tuple[Optional[int], Optional[int], Optional[str]]:
    """Parse (width, height, error) from PNG IHDR chunk."""
    if len(data) < 24 or data[0:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        return None, None, "Invalid PNG header."
    width, height = struct.unpack(">II", data[16:24])
    return (width, height, None) if width > 0 and height > 0 else (None, None, "Invalid PNG dimensions.")


def parse_mp4_metadata(data: bytes) -> tuple[Optional[int], Optional[int], Optional[float], Optional[str]]:
    """Parse (width, height, duration_sec, error) from MP4 mvhd/tkhd atoms."""
    if len(data) < 16 or b"ftyp" not in data[:64]:
        return None, None, None, "Invalid MP4 header (missing ftyp box)."
    mvhd_idx = data.find(b"mvhd")
    if mvhd_idx == -1 or mvhd_idx + 24 > len(data):
        return None, None, None, "Invalid MP4 metadata (missing mvhd atom)."

    ver = data[mvhd_idx + 4]
    duration_sec: Optional[float] = None
    if ver == 0 and mvhd_idx + 24 <= len(data):
        timescale, dur = struct.unpack(">II", data[mvhd_idx + 16 : mvhd_idx + 24])
        if timescale > 0:
            duration_sec = round(dur / timescale, 2)
    elif ver == 1 and mvhd_idx + 36 <= len(data):
        timescale, dur = struct.unpack(">IQ", data[mvhd_idx + 24 : mvhd_idx + 36])
        if timescale > 0:
            duration_sec = round(dur / timescale, 2)

    if duration_sec is None:
        return None, None, None, "Invalid MP4 timescale or duration."

    width: Optional[int] = None
    height: Optional[int] = None
    pos = 0
    while True:
        tkhd_idx = data.find(b"tkhd", pos)
        if tkhd_idx == -1:
            break
        tver = data[tkhd_idx + 4] if tkhd_idx + 5 <= len(data) else 0
        dim_off = tkhd_idx + (80 if tver == 0 else 92)
        if dim_off + 8 <= len(data):
            w_fixed, h_fixed = struct.unpack(">II", data[dim_off : dim_off + 8])
            w_px, h_px = w_fixed >> 16, h_fixed >> 16
            if w_px > 0 and h_px > 0:
                width, height = w_px, h_px
                break
        pos = tkhd_idx + 4

    return width, height, duration_sec, None


class CreativeCache:
    """Persistent JSON cache keyed by media_path so each asset is analyzed at most once."""

    def __init__(self, cache_path: Path) -> None:
        self.cache_path = Path(cache_path)
        self._entries: dict[str, CreativeAnalysisRecord] = {}
        self.load()

    def load(self) -> None:
        if not self.cache_path.exists():
            self._entries = {}
            return
        raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
        self._entries = {
            k: CreativeAnalysisRecord.from_dict(v)
            for k, v in (raw.get("entries") or {}).items()
        }

    def save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 2,
            "entry_count": len(self._entries),
            "entries": {k: self._entries[k].to_dict() for k in sorted(self._entries)},
        }
        tmp_path = self.cache_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, self.cache_path)

    def get(self, media_path: str) -> Optional[CreativeAnalysisRecord]:
        return self._entries.get(media_path)

    def put(self, record: CreativeAnalysisRecord) -> None:
        self._entries[record.media_path] = record

    def __len__(self) -> int:
        return len(self._entries)


def default_local_backend() -> CreativeVisionBackend:
    """Select WindowsLocalVisionBackend when available, else LocalMetadataBackend."""
    helper = Path(__file__).resolve().parent / "local_vision_helper.ps1"
    if sys.platform == "win32" and helper.exists():
        return WindowsLocalVisionBackend(helper_path=helper)
    return LocalMetadataBackend()


class CreativeAnalyzerPipeline:
    """Reusable creative-analysis pipeline with local vision/OCR/video + cache."""

    def __init__(
        self,
        dataset_dir: Path,
        cache_path: Path,
        backend: Optional[CreativeVisionBackend] = None,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.cache = CreativeCache(cache_path)
        self.backend: CreativeVisionBackend = backend or default_local_backend()
        self.cache_hits = 0
        self.cache_misses = 0

    def _prepare_base_record(self, rel_path: str) -> tuple[Optional[Path], CreativeAnalysisRecord, bool]:
        """Validate header & cache status; returns (full_path, record, needs_backend)."""
        norm_path = rel_path.replace("\\", "/").strip()
        full_path = self.dataset_dir / norm_path

        if not full_path.exists() or not full_path.is_file():
            self.cache_misses += 1
            return None, CreativeAnalysisRecord(
                media_path=norm_path,
                media_type=self._infer_media_type(norm_path),
                status="missing",
                sha256=None,
                file_size_bytes=None,
                width=None,
                height=None,
                aspect_ratio=None,
                duration_sec=None,
                analysis_source=self.backend.backend_name,
                visual_summary="",
                ocr_status="unavailable",
                error=f"Media file not found: {norm_path}",
            ), False

        sha = compute_sha256(full_path)
        cached = self.cache.get(norm_path)
        if cached is not None and cached.status == "ok" and cached.sha256 == sha:
            if cached.analysis_source == self.backend.backend_name or (
                self.backend.backend_name in ("local_metadata_only", "local_vision")
                and cached.analysis_source == "vision_api"
            ):
                self.cache_hits += 1
                return full_path, cached, False

        self.cache_misses += 1
        data = full_path.read_bytes()
        size_bytes = len(data)
        ext = full_path.suffix.lower()
        media_type = self._infer_media_type(norm_path)

        width: Optional[int] = None
        height: Optional[int] = None
        duration_sec: Optional[float] = None
        err: Optional[str] = None

        if ext in (".jpg", ".jpeg"):
            width, height, err = parse_jpeg_dimensions(data)
        elif ext == ".png":
            width, height, err = parse_png_dimensions(data)
        elif ext in VIDEO_EXTS:
            width, height, duration_sec, err = parse_mp4_metadata(data)
        else:
            err = f"Unsupported media format: {ext or 'none'}"

        if err is not None:
            rec = CreativeAnalysisRecord(
                media_path=norm_path,
                media_type=media_type,
                status="invalid",
                sha256=sha,
                file_size_bytes=size_bytes,
                width=width,
                height=height,
                aspect_ratio=_format_aspect_ratio(width, height),
                duration_sec=duration_sec,
                analysis_source=self.backend.backend_name,
                visual_summary="",
                ocr_status="error",
                error=err,
            )
            self.cache.put(rec)
            return None, rec, False

        base = CreativeAnalysisRecord(
            media_path=norm_path,
            media_type=media_type,
            status="ok",
            sha256=sha,
            file_size_bytes=size_bytes,
            width=width,
            height=height,
            aspect_ratio=_format_aspect_ratio(width, height),
            duration_sec=duration_sec,
            analysis_source=self.backend.backend_name,
            visual_summary="",
        )
        return full_path, base, True

    def analyze_media(self, rel_path: str, force_refresh: bool = False) -> CreativeAnalysisRecord:
        """Analyze one relative media path, reusing cached result if unchanged."""
        norm_path = rel_path.replace("\\", "/").strip()
        if force_refresh:
            # Force miss by bypassing cache entry temporarily
            old = self.cache._entries.pop(norm_path, None)
            full_path, base, needs_backend = self._prepare_base_record(norm_path)
            if not needs_backend and old is not None and base.status != "ok":
                return base
        else:
            full_path, base, needs_backend = self._prepare_base_record(norm_path)

        if not needs_backend or full_path is None:
            return base

        enriched = self.backend.analyze(full_path, norm_path, base.media_type, base)
        self.cache.put(enriched)
        return enriched

    def analyze_ad(self, ad: AdRecord) -> AdCreativeProfile:
        """Analyze all media assets linked to an AdRecord."""
        recs = tuple(self.analyze_media(mp) for mp in ad.media_paths)
        return AdCreativeProfile(
            ad_id=ad.ad_id,
            campaign_id=ad.campaign_id,
            brand=ad.brand,
            ad_source=ad.ad_source,
            ad_copy=ad.ad_copy,
            cta=ad.cta,
            media_records=recs,
            is_text_only=len(ad.media_paths) == 0,
        )

    def analyze_store(self, store: DatasetStore, persist: bool = True) -> dict[str, AdCreativeProfile]:
        """Analyze all 221 ads in store, batching uncached media files for efficiency."""
        unique_paths = sorted(
            {mp for ad in store.ads_by_id.values() for mp in ad.media_paths}
        )
        pending_batch: list[tuple[Path, CreativeAnalysisRecord]] = []
        resolved: dict[str, CreativeAnalysisRecord] = {}

        for mp in unique_paths:
            full_path, base, needs_backend = self._prepare_base_record(mp)
            if not needs_backend or full_path is None:
                resolved[mp] = base
            else:
                pending_batch.append((full_path, base))

        if pending_batch:
            if hasattr(self.backend, "analyze_batch"):
                batch_out = self.backend.analyze_batch(pending_batch)  # type: ignore[attr-defined]
                for rec in batch_out.values():
                    self.cache.put(rec)
                    resolved[rec.media_path] = rec
            else:
                for fp, base in pending_batch:
                    enriched = self.backend.analyze(fp, base.media_path, base.media_type, base)
                    self.cache.put(enriched)
                    resolved[enriched.media_path] = enriched

        profiles: dict[str, AdCreativeProfile] = {}
        for ad_id in sorted(store.ads_by_id):
            ad = store.ads_by_id[ad_id]
            recs = tuple(resolved[mp] for mp in ad.media_paths if mp in resolved)
            profiles[ad_id] = AdCreativeProfile(
                ad_id=ad.ad_id,
                campaign_id=ad.campaign_id,
                brand=ad.brand,
                ad_source=ad.ad_source,
                ad_copy=ad.ad_copy,
                cta=ad.cta,
                media_records=recs,
                is_text_only=len(ad.media_paths) == 0,
            )

        if persist:
            self.cache.save()
        return profiles

    @staticmethod
    def _infer_media_type(rel_path: str) -> str:
        ext = Path(rel_path).suffix.lower()
        if ext in IMAGE_EXTS:
            return "image"
        if ext in VIDEO_EXTS:
            return "video"
        return "unknown"
