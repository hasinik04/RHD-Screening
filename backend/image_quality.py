from pathlib import Path

import cv2
import numpy as np


def assess_image_quality(image_path):
    image = cv2.imread(str(Path(image_path)))

    if image is None:
        raise ValueError("Unable to read the uploaded image.")

    height, width = image.shape[:2]

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    blur_score = float(
        cv2.Laplacian(gray, cv2.CV_64F).var()
    )

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    colour_ratio = float(
        np.mean(hsv[:, :, 1] > 60) * 100
    )

    warnings = []

    if width < 112 or height < 112:
        warnings.append(
            "Low image resolution."
        )

    if blur_score < 30:
        warnings.append(
            "Image may contain excessive blur."
        )

    if brightness < 15:
        warnings.append(
            "Image may be excessively dark."
        )

    if brightness > 230:
        warnings.append(
            "Image may be excessively bright."
        )

    if contrast < 15:
        warnings.append(
            "Image may have insufficient contrast."
        )

    return {
        "status": (
            "review_required"
            if warnings
            else "basic_checks_passed"
        ),
        "width": width,
        "height": height,
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "blur_score": round(blur_score, 2),
        "colour_ratio_percent": round(colour_ratio, 2),
        "warnings": warnings,
        "echocardiogram_verified": False,
        "notice": (
            "Basic technical quality checks only. "
            "Confirm that the image is a genuine "
            "echocardiogram without external objects, "
            "monitor photographs or unrelated content."
        )
    }
