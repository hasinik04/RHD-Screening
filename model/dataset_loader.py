"""Class-balanced patient-level dataset splitting and PyTorch Dataset loader for RHD-labelled echocardiograms."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from backend.preprocessing import PreprocessingConfig, preprocess_bgr_stages
from dataset.prepare_dataset import validate_rhd_labelled_csv


@dataclass
class PatientSplitResult:
    """Class-balanced, disjoint patient-level train/val/test record splits."""

    train_records: list[dict[str, Any]]
    val_records: list[dict[str, Any]]
    test_records: list[dict[str, Any]]
    train_patients: int
    val_patients: int
    test_patients: int
    train_patient_ids: list[str]
    val_patient_ids: list[str]
    test_patient_ids: list[str]
    train_class_counts: dict[str, int]
    val_class_counts: dict[str, int]
    test_class_counts: dict[str, int]


def _allocate_class_patient_counts(n_patients: int, train_ratio: float, val_ratio: float) -> tuple[int, int, int]:
    """Allocate integer patient counts for one class into (train, val, test), keeping >=1 per split when n>=3."""
    if n_patients < 3:
        raise ValueError(
            f"Each class requires at least 3 unique patients for balanced train/val/test splits; got {n_patients}."
        )
    n_train = max(1, int(round(n_patients * train_ratio)))
    n_val = max(1, int(round(n_patients * val_ratio)))
    n_test = n_patients - n_train - n_val

    while n_test < 1:
        if n_train > n_val and n_train > 1:
            n_train -= 1
        elif n_val > 1:
            n_val -= 1
        else:
            n_train -= 1
        n_test = n_patients - n_train - n_val

    return n_train, n_val, n_test


def _count_classes(records: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "0_Non-RHD": sum(1 for r in records if int(r["label"]) == 0),
        "1_RHD": sum(1 for r in records if int(r["label"]) == 1),
    }


def split_records_by_patient(
    records: list[dict[str, Any]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> PatientSplitResult:
    """Split records strictly at patient_id level with per-class stratification to prevent data leakage."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}.")

    patient_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    patient_labels: dict[str, set[int]] = defaultdict(set)
    for rec in records:
        pid = str(rec["patient_id"])
        lbl = int(rec["label"])
        patient_records[pid].append(rec)
        patient_labels[pid].add(lbl)

    conflicting = [pid for pid, lbls in patient_labels.items() if len(lbls) > 1]
    if conflicting:
        raise ValueError(
            f"Patient(s) {conflicting[:5]} have conflicting labels across records; patient-level label must be consistent."
        )

    class_to_patients: dict[int, list[str]] = {0: [], 1: []}
    for pid, lbls in sorted(patient_labels.items()):
        lbl = next(iter(lbls))
        class_to_patients[lbl].append(pid)

    if len(class_to_patients[0]) < 3 or len(class_to_patients[1]) < 3:
        raise ValueError(
            "Class-balanced patient-level splitting requires at least 3 unique patients in both Non-RHD (0) "
            f"and RHD (1) classes; found Non-RHD={len(class_to_patients[0])}, RHD={len(class_to_patients[1])}."
        )

    rng = np.random.default_rng(seed)
    train_pids: list[str] = []
    val_pids: list[str] = []
    test_pids: list[str] = []

    for cls_label in (0, 1):
        pids = list(class_to_patients[cls_label])
        rng.shuffle(pids)
        n_train, n_val, _ = _allocate_class_patient_counts(len(pids), train_ratio, val_ratio)
        train_pids.extend(pids[:n_train])
        val_pids.extend(pids[n_train : n_train + n_val])
        test_pids.extend(pids[n_train + n_val :])

    train_p = set(train_pids)
    val_p = set(val_pids)
    test_p = set(test_pids)

    assert train_p.isdisjoint(val_p), "Data leakage detected between train and val patients."
    assert train_p.isdisjoint(test_p), "Data leakage detected between train and test patients."
    assert val_p.isdisjoint(test_p), "Data leakage detected between val and test patients."

    train_records = [rec for pid in sorted(train_p) for rec in patient_records[pid]]
    val_records = [rec for pid in sorted(val_p) for rec in patient_records[pid]]
    test_records = [rec for pid in sorted(test_p) for rec in patient_records[pid]]

    return PatientSplitResult(
        train_records=train_records,
        val_records=val_records,
        test_records=test_records,
        train_patients=len(train_p),
        val_patients=len(val_p),
        test_patients=len(test_p),
        train_patient_ids=sorted(train_p),
        val_patient_ids=sorted(val_p),
        test_patient_ids=sorted(test_p),
        train_class_counts=_count_classes(train_records),
        val_class_counts=_count_classes(val_records),
        test_class_counts=_count_classes(test_records),
    )


class RHDEchocardiogramDataset(Dataset):
    """PyTorch Dataset using the identical preprocessing pipeline as FastAPI inference."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        preprocessing_config: PreprocessingConfig | None = None,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.records = records
        self.config = (preprocessing_config or PreprocessingConfig()).validated()
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.records)

    def _augment_bgr(self, bgr: np.ndarray) -> np.ndarray:
        """Apply conservative anatomical augmentation on training frames only."""
        out = bgr.copy()
        angle = float(self.rng.uniform(-6.0, 6.0))
        h, w = out.shape[:2]
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        out = cv2.warpAffine(out, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        alpha = float(self.rng.uniform(0.92, 1.08))
        beta = float(self.rng.uniform(-8.0, 8.0))
        out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        return out

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        bgr = cv2.imread(rec["file_path"], cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            raise ValueError(f"Unable to read image at {rec['file_path']}")
        if self.augment:
            bgr = self._augment_bgr(bgr)
        stages = preprocess_bgr_stages(bgr, self.config)
        tensor = stages["model_tensor"]
        label = torch.tensor(int(rec["label"]), dtype=torch.long)
        return tensor, label


def load_rhd_splits(
    csv_path: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[PatientSplitResult, dict[str, Any]]:
    """Validate an RHD-labelled CSV and return class-balanced patient-level splits + summary."""
    validated = validate_rhd_labelled_csv(csv_path)
    splits = split_records_by_patient(
        validated["records"],
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    summary = {k: v for k, v in validated.items() if k != "records"}
    return splits, summary
