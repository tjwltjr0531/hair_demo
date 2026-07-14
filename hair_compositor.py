"""
헤어스타일 PNG(RGBA, 투명 배경)를 얼굴 사진에 합성하는 모듈.

절차:
  1) 원본 사진에서 기존 머리카락 영역을 inpaint로 제거(배경/두피 톤으로 채움).
  2) 헤어스타일 이미지에 정의된 3개의 앵커 포인트(정수리 중앙, 좌/우 관자놀이)를
     대상 사진의 대응 랜드마크 좌표로 매핑하는 affine 변환을 계산.
  3) 헤어스타일 이미지를 워핑한 뒤, 알파 채널 기준으로 부드럽게 블렌딩.
"""
from typing import Tuple

import cv2
import numpy as np

from landmarks import FaceLandmarks


def _target_anchor_points(face: FaceLandmarks) -> np.ndarray:
    """사진 속 얼굴에서 헤어스타일을 정렬할 3개 기준점(정수리/좌우 관자놀이)."""
    forehead = face.get("forehead_top")
    left_temple = face.get("left_temple")
    right_temple = face.get("right_temple")
    face_length = float(np.linalg.norm(forehead - face.get("chin")))

    # 헤어라인보다 조금 더 위, 정수리에 가까운 지점을 top-center 앵커로 사용.
    top_center = forehead.copy()
    top_center[1] -= face_length * 0.35

    return np.array([top_center, left_temple, right_temple], dtype=np.float32)


def remove_existing_hair(image_bgr: np.ndarray, hair_mask: np.ndarray) -> np.ndarray:
    mask_bin = (hair_mask > 30).astype(np.uint8) * 255
    if mask_bin.sum() == 0:
        return image_bgr.copy()
    inpainted = cv2.inpaint(image_bgr, mask_bin, inpaintRadius=15, flags=cv2.INPAINT_TELEA)
    return inpainted


def warp_hairstyle(style_rgba: np.ndarray, style_anchors: np.ndarray,
                    face: FaceLandmarks) -> np.ndarray:
    """헤어스타일 이미지를 대상 사진 크기의 캔버스로 워핑(affine)합니다.

    반환값: (H, W, 4) RGBA, 대상 사진과 동일한 해상도.
    """
    target_anchors = _target_anchor_points(face)
    M = cv2.getAffineTransform(style_anchors.astype(np.float32), target_anchors)
    warped = cv2.warpAffine(
        style_rgba, M, (face.image_w, face.image_h),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    return warped


def blend(base_bgr: np.ndarray, warped_rgba: np.ndarray, feather: int = 7) -> np.ndarray:
    alpha = warped_rgba[:, :, 3].astype(np.float32) / 255.0
    if feather > 0:
        alpha = cv2.GaussianBlur(alpha, (feather * 2 + 1, feather * 2 + 1), 0)
    alpha3 = np.dstack([alpha, alpha, alpha])
    style_rgb = warped_rgba[:, :, :3].astype(np.float32)
    base = base_bgr.astype(np.float32)
    out = style_rgb * alpha3 + base * (1 - alpha3)
    return out.astype(np.uint8)


def composite_hairstyle(
    image_bgr: np.ndarray,
    face: FaceLandmarks,
    hair_mask: np.ndarray,
    style_rgba: np.ndarray,
    style_anchors: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """전체 합성 파이프라인. (결과 이미지, 워핑된 스타일 RGBA)를 반환."""
    base = remove_existing_hair(image_bgr, hair_mask)
    warped = warp_hairstyle(style_rgba, style_anchors, face)
    result = blend(base, warped)
    return result, warped
