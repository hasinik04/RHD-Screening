"""Permanent cross-user analysis isolation tests."""

import secrets
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from backend import main


def create_user(client, email):
    password = secrets.token_urlsafe(24)

    response = client.post(
        "/api/auth/register",
        json={
            "name": "Isolation Test User",
            "email": email,
            "password": password,
        },
    )

    assert response.status_code == 201

    response = client.post(
        "/api/auth/login",
        json={"email": email, "password": password},
    )

    assert response.status_code == 200


@pytest.fixture
def isolated_users(isolated_api):
    with TestClient(main.app) as owner:
        with TestClient(main.app) as other:
            with TestClient(main.app) as guest:

                create_user(owner, "owner@example.com")
                create_user(other, "other@example.com")

                image = np.zeros((224, 224, 3), dtype=np.uint8)

                cv2.ellipse(
                    image,
                    (112, 112),
                    (70, 90),
                    0,
                    0,
                    360,
                    (180, 180, 180),
                    -1,
                )

                success, encoded = cv2.imencode(".png", image)
                assert success

                response = owner.post(
                    "/api/upload",
                    files={
                        "file": (
                            "synthetic_test.png",
                            encoded.tobytes(),
                            "image/png",
                        )
                    },
                )

                assert response.status_code == 200

                aid = response.json()["analysis_id"]

                yield owner, other, guest, aid


def test_owner_can_access_analysis(isolated_users):
    owner, other, guest, aid = isolated_users

    assert owner.get(
        f"/api/analysis/{aid}/status"
    ).status_code == 200


def test_guest_cannot_access_analysis(isolated_users):
    owner, other, guest, aid = isolated_users

    assert guest.get(
        f"/api/analysis/{aid}/status"
    ).status_code == 401


def test_other_user_cannot_access_status(isolated_users):
    owner, other, guest, aid = isolated_users

    assert other.get(
        f"/api/analysis/{aid}/status"
    ).status_code == 404


def test_other_user_cannot_restore_analysis(isolated_users):
    owner, other, guest, aid = isolated_users

    assert other.get(
        f"/api/analysis/{aid}/restore"
    ).status_code == 404


def test_other_user_cannot_extract_frames(isolated_users):
    owner, other, guest, aid = isolated_users

    response = other.post(
        "/api/extract-frames",
        json={"analysis_id": aid, "max_frames": 20},
    )

    assert response.status_code == 404


def test_other_user_cannot_delete_analysis(isolated_users):
    owner, other, guest, aid = isolated_users

    assert other.delete(
        f"/api/analysis/{aid}"
    ).status_code == 404

    assert owner.get(
        f"/api/analysis/{aid}/status"
    ).status_code == 200


def test_owner_can_extract_frames(isolated_users):
    owner, other, guest, aid = isolated_users

    response = owner.post(
        "/api/extract-frames",
        json={"analysis_id": aid, "max_frames": 20},
    )

    assert response.status_code == 200
    assert response.json()["extracted_count"] == 1


def test_owner_can_delete_analysis(isolated_users):
    owner, other, guest, aid = isolated_users

    assert owner.delete(
        f"/api/analysis/{aid}"
    ).status_code == 200

    assert owner.get(
        f"/api/analysis/{aid}/status"
    ).status_code == 404


@pytest.fixture
def extracted_image(isolated_users):
    owner, other, guest, aid = isolated_users

    response = owner.post(
        "/api/extract-frames",
        json={"analysis_id": aid, "max_frames": 20},
    )

    assert response.status_code == 200

    session_dir = main.TEMP_SESSIONS_DIR / aid
    images = list(session_dir.rglob("*.png"))

    assert images

    relative_path = images[0].relative_to(session_dir).as_posix()
    url = f"/api/analysis/{aid}/file/{relative_path}"

    return owner, other, guest, url


def test_owner_can_access_image(extracted_image):
    owner, other, guest, url = extracted_image

    response = owner.get(url)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/")


def test_other_user_cannot_access_image(extracted_image):
    owner, other, guest, url = extracted_image

    assert owner.get(url).status_code == 200
    assert other.get(url).status_code == 404


def test_guest_cannot_access_image(extracted_image):
    owner, other, guest, url = extracted_image

    assert owner.get(url).status_code == 200
    assert guest.get(url).status_code == 401


@pytest.fixture
def generated_report(isolated_users):
    owner, other, guest, aid = isolated_users

    response = owner.post(
        "/api/extract-frames",
        json={"analysis_id": aid, "max_frames": 20},
    )

    assert response.status_code == 200

    response = owner.post(
        "/api/preprocess",
        json={
            "analysis_id": aid,
            "median_kernel_size": 3,
            "clahe_clip_limit": 2.0,
            "clahe_tile_grid_size": 8,
        },
    )

    assert response.status_code == 200

    response = owner.post(
        "/api/analyse",
        json={"analysis_id": aid, "threshold": 0.5},
    )

    assert response.status_code == 200

    response = owner.post(
        "/api/roi",
        json={
            "analysis_id": aid,
            "frame_position": 0,
            "center_x": 0.42,
            "center_y": 0.58,
            "width": 0.30,
            "height": 0.24,
            "mask_strength": 0.8,
        },
    )

    assert response.status_code == 200

    response = owner.post(
        "/api/report",
        json={"analysis_id": aid, "frame_position": 0},
    )

    assert response.status_code == 200

    url = response.json()["download_url"]

    return owner, other, guest, url


def test_owner_can_download_report(generated_report):
    owner, other, guest, url = generated_report

    response = owner.get(url)

    assert response.status_code == 200
    assert response.content.startswith(b"%PDF")
    assert response.headers["content-type"] == "application/pdf"


def test_other_user_cannot_download_report(generated_report):
    owner, other, guest, url = generated_report

    assert owner.get(url).status_code == 200
    assert other.get(url).status_code == 404


def test_guest_cannot_download_report(generated_report):
    owner, other, guest, url = generated_report

    assert owner.get(url).status_code == 200
    assert guest.get(url).status_code == 401
