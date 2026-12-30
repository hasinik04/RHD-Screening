r"""GPU-compatible technical test suite for training, patient-level evaluation, video conversion, and Grad-CAM.

Designed to run directly in `.venv-gpu` (`.\.venv-gpu\Scripts\python.exe tests/test_training_gpu.py`)
as well as via pytest in `.venv`. Uses isolated temporary synthetic fixtures only and never writes
fake RHD weights into `model/weights/` or assigns artificial labels to EchoNet-Dynamic.
"""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.gradcam import (
    EfficientNetGradCAM,
    colorize_and_overlay_heatmap,
    generate_gradcam_for_frame,
)
from backend.inference import (
    CLASS_MAPPING,
    SCREENING_LABELS,
    build_rhd_efficientnet_b0,
    load_trusted_checkpoint,
    run_frame_inference,
)
from backend.preprocessing import PreprocessingConfig, preprocess_file_for_model
from dataset.prepare_dataset import convert_labelled_videos_to_frames
from model.dataset_loader import RHDEchocardiogramDataset, split_records_by_patient
from model.evaluate import compute_patient_level_metrics, evaluate_model_on_records
from model.train import train_rhd_model


def _make_synthetic_frame(path: Path, value: int, size: tuple[int, int] = (112, 112)) -> Path:
    rng = np.random.default_rng(value + 100)
    img = rng.integers(max(0, value - 20), min(255, value + 20), size=(size[1], size[0], 3), dtype=np.uint8)
    cv2.circle(img, (size[0] // 2, size[1] // 2), 24, (240, 240, 240), 2)
    cv2.imwrite(str(path), img)
    return path


def _make_synthetic_avi(path: Path, num_frames: int, seed: int = 1) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, 25.0, (112, 112))
    assert writer.isOpened(), f"Failed to create synthetic video {path}"
    rng = np.random.default_rng(seed)
    for idx in range(num_frames):
        frame = rng.integers(20, 200, size=(112, 112, 3), dtype=np.uint8)
        cv2.putText(frame, str(idx), (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()
    return path


class TestTrainingAndGradCAMPipeline(unittest.TestCase):
    def test_class_balanced_patient_level_splitting_no_leakage(self):
        records = []
        # 10 Non-RHD patients (3 frames each) + 10 RHD patients (2 frames each)
        for p in range(10):
            for f in range(3):
                records.append({"file_path": f"neg_{p}_{f}.png", "patient_id": f"NEG_{p}", "label": 0})
        for p in range(10):
            for f in range(2):
                records.append({"file_path": f"pos_{p}_{f}.png", "patient_id": f"POS_{p}", "label": 1})

        splits = split_records_by_patient(records, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42)

        train_p = set(splits.train_patient_ids)
        val_p = set(splits.val_patient_ids)
        test_p = set(splits.test_patient_ids)
        self.assertTrue(train_p.isdisjoint(val_p))
        self.assertTrue(train_p.isdisjoint(test_p))
        self.assertTrue(val_p.isdisjoint(test_p))

        # Every split must contain both classes
        for counts in (splits.train_class_counts, splits.val_class_counts, splits.test_class_counts):
            self.assertGreater(counts["0_Non-RHD"], 0)
            self.assertGreater(counts["1_RHD"], 0)

    def test_labelled_video_to_frame_conversion_max_20_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            v_long_0 = _make_synthetic_avi(tmp_dir / "pat0.avi", num_frames=35, seed=10)
            v_short_1 = _make_synthetic_avi(tmp_dir / "pat1.avi", num_frames=8, seed=20)
            src_csv = tmp_dir / "videos.csv"
            with src_csv.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=["file_path", "patient_id", "label"])
                writer.writeheader()
                writer.writerow({"file_path": str(v_long_0), "patient_id": "P0", "label": 0})
                writer.writerow({"file_path": str(v_short_1), "patient_id": "P1", "label": 1})

            out_dir = tmp_dir / "frames"
            out_csv = tmp_dir / "frames.csv"
            summary = convert_labelled_videos_to_frames(
                source_csv_path=src_csv,
                output_frames_dir=out_dir,
                output_csv_path=out_csv,
                max_frames_per_video=20,
            )
            self.assertEqual(summary["videos_processed"], 2)
            self.assertEqual(summary["total_extracted_frames"], 28)
            self.assertEqual(summary["class_counts"]["0_Non-RHD"], 20)
            self.assertEqual(summary["class_counts"]["1_RHD"], 8)
            self.assertTrue(out_csv.is_file())

    def test_identical_preprocessing_and_training_checkpoint_gpu_if_available(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            csv_path = tmp_dir / "rhd_frames.csv"
            records = []
            with csv_path.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=["file_path", "patient_id", "label"])
                writer.writeheader()
                # 6 Non-RHD patients and 6 RHD patients (2 frames per patient = 24 frames)
                for p in range(6):
                    for f in range(2):
                        fp = _make_synthetic_frame(tmp_dir / f"neg_{p}_{f}.png", value=40 + p)
                        row = {"file_path": str(fp), "patient_id": f"PAT_NEG_{p}", "label": 0}
                        writer.writerow(row)
                        records.append(row)
                for p in range(6):
                    for f in range(2):
                        fp = _make_synthetic_frame(tmp_dir / f"pos_{p}_{f}.png", value=180 + p)
                        row = {"file_path": str(fp), "patient_id": f"PAT_POS_{p}", "label": 1}
                        writer.writerow(row)
                        records.append(row)

            pre_cfg = PreprocessingConfig(median_kernel_size=3, clahe_clip_limit=2.0, clahe_tile_grid_size=8)
            ds = RHDEchocardiogramDataset(records[:2], preprocessing_config=pre_cfg, augment=False)
            ds_tensor, _ = ds[0]
            inf_tensor, _ = preprocess_file_for_model(Path(records[0]["file_path"]), pre_cfg)
            self.assertTrue(torch.allclose(ds_tensor, inf_tensor, atol=1e-6))

            ckpt_out = tmp_dir / "temp_rhd_model.pth"
            curves_out = tmp_dir / "curves.png"
            cm_out = tmp_dir / "cm.png"

            result = train_rhd_model(
                csv_path=csv_path,
                checkpoint_out=ckpt_out,
                epochs=2,
                batch_size=2,
                learning_rate=1e-4,
                seed=42,
                early_stopping_patience=2,
                use_imagenet_pretrained=False,
                preprocessing_config=pre_cfg,
                curves_out=curves_out,
                cm_out=cm_out,
                verbose=True,
            )

            expected_device = "cuda" if torch.cuda.is_available() else "cpu"
            self.assertEqual(result["device_used"], expected_device)
            self.assertTrue(ckpt_out.is_file())
            self.assertIn("patient_level_metrics", result["evaluation_results"])
            self.assertIn("frame_level_metrics", result["evaluation_results"])

            # Verify trusted weights_only=True checkpoint loading and saved metadata
            loaded_model, status = load_trusted_checkpoint(ckpt_out)
            self.assertTrue(status.available)
            self.assertIsNotNone(loaded_model)
            self.assertIsNotNone(status.patient_splits)
            self.assertEqual(status.preprocessing_config["median_kernel_size"], 3)
            self.assertEqual(status.training_metadata["hyperparameters"]["batch_size"], 2)
            self.assertEqual(len(status.training_metadata["history"]["val_loss"]), 2)
            self.assertEqual(len(status.training_metadata["history"]["val_patient_acc"]), 2)

            # Verify patient-level aggregation helper directly
            pat_metrics = compute_patient_level_metrics(
                [
                    {"patient_id": "A", "label": 0},
                    {"patient_id": "A", "label": 0},
                    {"patient_id": "B", "label": 1},
                    {"patient_id": "B", "label": 1},
                ],
                [0.1, 0.2, 0.8, 0.9],
                threshold=0.5,
            )
            self.assertEqual(pat_metrics["total_patients"], 2)
            self.assertEqual(pat_metrics["accuracy"], 1.0)

            # Verify inference uses identical checkpoint preprocessing
            inf = run_frame_inference(
                frame_paths=[Path(records[0]["file_path"])],
                input_type="image",
                weights_path=ckpt_out,
            )
            self.assertTrue(inf["model_available"])

    def test_gradcam_target_class_reporting_and_zero_constant_heatmap_handling(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            frame_path = _make_synthetic_frame(tmp_dir / "frame.png", value=120)

            # Build a model whose classifier strongly predicts class 0 regardless of features
            model = build_rhd_efficientnet_b0(num_classes=2, use_imagenet_pretrained=False)
            with torch.no_grad():
                model.classifier[1].weight.zero_()
                model.classifier[1].bias.copy_(torch.tensor([5.0, -5.0]))

            ckpt_path = tmp_dir / "biased_ckpt.pth"
            torch.save(
                {
                    "rhd_trained": True,
                    "architecture": "EfficientNet-B0",
                    "model_version": "test",
                    "class_mapping": CLASS_MAPPING,
                    "screening_labels": SCREENING_LABELS,
                    "preprocessing_config": PreprocessingConfig().to_dict(),
                    "model_state_dict": model.state_dict(),
                },
                ckpt_path,
            )

            # Request Grad-CAM for target_class=1 while actual prediction is class 0
            res = generate_gradcam_for_frame(
                frame_path=frame_path,
                output_dir=tmp_dir / "cam",
                frame_prefix="f0",
                target_class=1,
                weights_path=ckpt_path,
            )
            self.assertTrue(res["model_available"])
            self.assertEqual(res["predicted_class_index"], 0)
            self.assertEqual(res["predicted_class"], "Non-RHD")
            self.assertEqual(res["target_class_index"], 1)
            self.assertEqual(res["target_class"], "RHD")
            self.assertGreater(res["confidence_score"], 0.99)
            self.assertLess(res["target_class_probability"], 0.01)

            # Zeroed classifier weights produce zero gradients -> non_informative_heatmap=True and unmodified overlay
            self.assertTrue(res["non_informative_heatmap"])
            orig = cv2.imread(str(frame_path))
            overlay = cv2.imread(str(res["overlay_path"]))
            self.assertTrue(np.array_equal(orig, overlay))

            # Constant non-zero heatmap must also produce unmodified overlay (not solid-blue JET wash)
            const_map = np.full((7, 7), 0.5, dtype=np.float32)
            resized_01, cmap_bgr, overlay_const = colorize_and_overlay_heatmap(orig, const_map, opacity=0.45)
            self.assertEqual(float(np.max(resized_01)), 0.0)
            self.assertEqual(int(np.max(cmap_bgr)), 0)
            self.assertTrue(np.array_equal(orig, overlay_const))


if __name__ == "__main__":
    unittest.main(verbosity=2)
