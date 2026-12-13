"""Unit, integration, edge-case, caching, OCR, and video-scene tests for Phase 2."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from creative_analyzer import (
    CreativeAnalysisRecord,
    CreativeAnalyzerPipeline,
    GeminiVisionBackend,
    LocalMetadataBackend,
    PaidVisionAPIGateError,
    WindowsLocalVisionBackend,
    parse_jpeg_dimensions,
    parse_mp4_metadata,
)
from db_loader import DatasetStore, load_requests_csv
from evidence_pack import build_case_evidence_pack
from reasoning_agent import CampaignReasoningAgent, build_prompt_payload
from request_analyzer import analyze_request


class CountingMockBackend:
    """Mock vision backend counting how many times each media file is analyzed."""

    backend_name = "mock"

    def __init__(self) -> None:
        self.calls: list[str] = []

    def analyze(
        self,
        full_path: Path,
        rel_path: str,
        media_type: str,
        base_record: CreativeAnalysisRecord,
    ) -> CreativeAnalysisRecord:
        self.calls.append(rel_path)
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
            visual_summary=f"Mock summary for {rel_path}",
            spatial_regions={"top": "logo", "bottom": "disclaimer"},
            detected_text_or_offers=("Mock CTA",),
            creative_tags=("mock",),
            ocr_text="Mock CTA",
            ocr_status="ok",
            quality_metrics={"orientation": "portrait", "quality_label": "normal_balanced"},
        )


class Phase2CreativeUnitTests(unittest.TestCase):
    """Unit and edge-case tests for creative analysis, caching, OCR, and error handling."""

    def test_cache_deduplicates_and_persists(self) -> None:
        sample_jpg = next((DATASET_DIR / "media").rglob("*.jpg"))
        rel_jpg = sample_jpg.relative_to(DATASET_DIR).as_posix()

        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / "creative_catalog.json"
            backend = CountingMockBackend()
            pipe = CreativeAnalyzerPipeline(DATASET_DIR, cache_file, backend=backend)

            rec1 = pipe.analyze_media(rel_jpg)
            rec2 = pipe.analyze_media(rel_jpg)
            pipe.cache.save()

            self.assertEqual(rec1.status, "ok")
            self.assertEqual(len(backend.calls), 1)
            self.assertEqual(pipe.cache_hits, 1)
            self.assertEqual(rec1.sha256, rec2.sha256)

            backend2 = CountingMockBackend()
            pipe2 = CreativeAnalyzerPipeline(DATASET_DIR, cache_file, backend=backend2)
            rec3 = pipe2.analyze_media(rel_jpg)
            self.assertEqual(len(backend2.calls), 0)
            self.assertEqual(pipe2.cache_hits, 1)
            self.assertEqual(rec3.visual_summary, f"Mock summary for {rel_jpg}")

    def test_cache_invalidation_on_content_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            img = tmp_root / "test.png"
            png_1x1 = (
                b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
                b"\x08\x02\x00\x00\x00\x90wS\xde"
            )
            img.write_bytes(png_1x1)
            cache_file = tmp_root / "cache.json"
            backend = CountingMockBackend()
            pipe = CreativeAnalyzerPipeline(tmp_root, cache_file, backend=backend)

            r1 = pipe.analyze_media("test.png")
            self.assertEqual(r1.width, 1)
            self.assertEqual(len(backend.calls), 1)

            png_2x1 = (
                b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x02\x00\x00\x00\x01"
                b"\x08\x02\x00\x00\x00"
            )
            img.write_bytes(png_2x1)
            r2 = pipe.analyze_media("test.png")
            self.assertEqual(r2.width, 2)
            self.assertEqual(len(backend.calls), 2)

    def test_missing_file_and_corrupted_media(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            (tmp_root / "bad.jpg").write_bytes(b"NOT_A_JPEG_FILE")
            (tmp_root / "bad.mp4").write_bytes(b"NOT_AN_MP4_FILE")
            (tmp_root / "notes.txt").write_text("unsupported", encoding="utf-8")

            pipe = CreativeAnalyzerPipeline(tmp_root, tmp_root / "cache.json", backend=LocalMetadataBackend())

            miss = pipe.analyze_media("does_not_exist.jpg")
            self.assertEqual(miss.status, "missing")
            self.assertIsNotNone(miss.error)

            bad_jpg = pipe.analyze_media("bad.jpg")
            self.assertEqual(bad_jpg.status, "invalid")
            self.assertEqual(bad_jpg.media_type, "image")
            self.assertIn("JPEG", bad_jpg.error or "")

            bad_mp4 = pipe.analyze_media("bad.mp4")
            self.assertEqual(bad_mp4.status, "invalid")
            self.assertEqual(bad_mp4.media_type, "video")
            self.assertIn("MP4", bad_mp4.error or "")

            bad_ext = pipe.analyze_media("notes.txt")
            self.assertEqual(bad_ext.status, "invalid")
            self.assertEqual(bad_ext.media_type, "unknown")

    def test_header_parsers_negative_inputs(self) -> None:
        w, h, err = parse_jpeg_dimensions(b"\xff\xd8\xff\xe0\x00\x00")
        self.assertIsNone(w)
        self.assertIsNotNone(err)

        mw, mh, md, merr = parse_mp4_metadata(b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00")
        self.assertIsNone(md)
        self.assertIsNotNone(merr)

    def test_paid_vision_backend_blocked_without_approval(self) -> None:
        sample_jpg = next((DATASET_DIR / "media").rglob("*.jpg"))
        rel_jpg = sample_jpg.relative_to(DATASET_DIR).as_posix()
        with tempfile.TemporaryDirectory() as tmp:
            pipe = CreativeAnalyzerPipeline(
                DATASET_DIR,
                Path(tmp) / "cache.json",
                backend=GeminiVisionBackend(allow_paid_api=False),
            )
            with self.assertRaises(PaidVisionAPIGateError):
                pipe.analyze_media(rel_jpg)

    def test_output_structure_json_serializable(self) -> None:
        sample_mp4 = next((DATASET_DIR / "media").rglob("*.mp4"))
        rel_mp4 = sample_mp4.relative_to(DATASET_DIR).as_posix()
        with tempfile.TemporaryDirectory() as tmp:
            pipe = CreativeAnalyzerPipeline(DATASET_DIR, Path(tmp) / "cache.json", backend=LocalMetadataBackend())
            rec = pipe.analyze_media(rel_mp4)
            serialized = json.dumps(rec.to_dict())
            roundtrip = CreativeAnalysisRecord.from_dict(json.loads(serialized))
            self.assertEqual(roundtrip, rec)
            self.assertEqual(roundtrip.media_type, "video")
            self.assertGreater(roundtrip.duration_sec or 0, 0)
            self.assertGreater(roundtrip.width or 0, 0)
            self.assertGreater(roundtrip.height or 0, 0)

    def test_ocr_failure_handled_gracefully(self) -> None:
        sample_jpg = next((DATASET_DIR / "media").rglob("*.jpg"))
        rel_jpg = sample_jpg.relative_to(DATASET_DIR).as_posix()
        backend = WindowsLocalVisionBackend()
        fake_raw = {
            str(sample_jpg.resolve()): {
                "path": str(sample_jpg.resolve()),
                "status": "ok",
                "media_type": "image",
                "width": 480,
                "height": 600,
                "brightness_mean": 120.0,
                "contrast_std": 45.0,
                "edge_density": 0.2,
                "saturation_mean": 0.3,
                "dominant_tone": "warm_red_amber",
                "ocr_text": "",
                "ocr_status": "error",
                "ocr_error": "Simulated OCR engine failure",
                "spatial_regions": {},
                "video_scenes": [],
                "error": None,
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            pipe = CreativeAnalyzerPipeline(DATASET_DIR, Path(tmp) / "cache.json", backend=backend)
            with patch.object(backend, "_run_helper", return_value=fake_raw):
                rec = pipe.analyze_media(rel_jpg)
        self.assertEqual(rec.status, "ok")
        self.assertEqual(rec.ocr_status, "error")
        self.assertEqual(rec.error, "Simulated OCR engine failure")
        self.assertEqual(rec.quality_metrics.get("orientation"), "portrait")


class Phase2DatasetIntegrationTests(unittest.TestCase):
    """Integration tests on real dataset images, videos, cache, and reasoning connection."""

    def test_analyze_all_221_ads_and_88_unique_media(self) -> None:
        store = DatasetStore(DATASET_DIR)
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / "creative_catalog.json"
            pipe = CreativeAnalyzerPipeline(DATASET_DIR, cache_file, backend=LocalMetadataBackend())
            profiles = pipe.analyze_store(store, persist=True)

            self.assertEqual(len(profiles), 221)
            self.assertEqual(len(pipe.cache), 88)
            self.assertEqual(pipe.cache_misses, 88)

            text_only_count = sum(1 for p in profiles.values() if p.is_text_only)
            self.assertEqual(text_only_count, 8)

            for p in profiles.values():
                for r in p.media_records:
                    self.assertEqual(r.status, "ok", msg=f"Failed media {r.media_path}: {r.error}")
                    self.assertGreater(r.width or 0, 0)
                    self.assertGreater(r.height or 0, 0)
                    if r.media_type == "video":
                        self.assertGreater(r.duration_sec or 0, 0)

            pipe2 = CreativeAnalyzerPipeline(DATASET_DIR, cache_file, backend=LocalMetadataBackend())
            pipe2.analyze_store(store, persist=False)
            self.assertEqual(pipe2.cache_misses, 0)
            self.assertGreater(pipe2.cache_hits, 0)

    def test_real_image_ocr_spatial_and_video_scene_analysis(self) -> None:
        if sys.platform != "win32":
            self.skipTest("WindowsLocalVisionBackend requires Windows.")
        with tempfile.TemporaryDirectory() as tmp:
            pipe = CreativeAnalyzerPipeline(
                DATASET_DIR,
                Path(tmp) / "vision_cache.json",
                backend=WindowsLocalVisionBackend(),
            )
            # 1. Image with spatial top/bottom OCR (Amul Nashik poster shows non-Nashik address in bottom 25%)
            img_rec = pipe.analyze_media("media/amul/nashik-scooping-parlour-1931441694681199.jpg")
            self.assertEqual(img_rec.status, "ok")
            self.assertEqual(img_rec.analysis_source, "local_vision")
            self.assertEqual(img_rec.ocr_status, "ok")
            self.assertIn("FLAVOURS", img_rec.ocr_text.upper())
            self.assertIn("MAHAVEER NAGAR", img_rec.spatial_regions.get("bottom_25_pct_ocr", "").upper())
            self.assertIn("brightness_mean", img_rec.quality_metrics)
            self.assertIn("contrast_std", img_rec.quality_metrics)

            # 2. Video with decoded frames and scene cuts (Starbucks pickup video)
            vid_rec = pipe.analyze_media("media/starbucks/scheduled-pickup-1094349916323568.mp4")
            self.assertEqual(vid_rec.status, "ok")
            self.assertEqual(vid_rec.analysis_source, "local_vision")
            self.assertGreaterEqual(len(vid_rec.video_scenes), 5)
            scene_cuts = vid_rec.quality_metrics.get("scene_change_timestamps_sec", [])
            self.assertGreaterEqual(len(scene_cuts), 2)

    def test_creative_evidence_connected_to_reasoning_pipeline(self) -> None:
        repo_cache = CODE_DIR / "cache" / "creative_catalog.json"
        if not repo_cache.exists():
            self.skipTest("Populated creative_catalog.json not present.")
        store = DatasetStore(DATASET_DIR)
        pipe = CreativeAnalyzerPipeline(DATASET_DIR, repo_cache, backend=WindowsLocalVisionBackend())
        profiles = pipe.analyze_store(store, persist=False)
        self.assertEqual(pipe.cache_misses, 0)

        reqs = {r.case_id: r for r in load_requests_csv(DATASET_DIR / "marketing_requests.csv")}
        pack_52 = build_case_evidence_pack(reqs["case_52"], store)
        ra_52 = analyze_request(pack_52)
        payload = build_prompt_payload(pack_52, ra_52, profiles)

        ad_71_media = payload["creatives"]["ad_71"]["media"][0]
        self.assertEqual(ad_71_media["analysis_source"], "local_vision")
        self.assertEqual(ad_71_media["ocr_status"], "ok")
        self.assertIn("bottom_25_pct_ocr", ad_71_media["spatial_regions"])

        rec, _ = CampaignReasoningAgent().decide_case(pack_52, profiles)
        self.assertTrue(any("bottom-25% OCR" in cr.get("reference", "") for cr in rec.creative_recommendations))


if __name__ == "__main__":
    unittest.main(verbosity=2)
