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

# cv2.inpaint 는 이 변보다 큰 이미지를 축소해서 처리한다(속도).
INPAINT_MAX_SIDE = 768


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


def head_hull(hair_mask: np.ndarray, face: FaceLandmarks) -> np.ndarray:
    """기존 머리 + 얼굴 타원을 감싸는 볼록껍질. '머리 덩어리'의 근사치."""
    m = (hair_mask > 30).astype(np.uint8) * 255
    cv2.fillPoly(m, [face.face_oval_polygon], 255)
    pts = cv2.findNonZero(m)
    hull = np.zeros_like(m)
    if pts is not None:
        cv2.fillConvexPoly(hull, cv2.convexHull(pts), 255)
    return hull


_INPAINTER = None
_INPAINTER_READY = False


def default_inpainter():
    """LaMa 인페인터를 한 번만 만들어 재사용한다. 없으면 None(→ cv2.inpaint)."""
    global _INPAINTER, _INPAINTER_READY
    if not _INPAINTER_READY:
        _INPAINTER_READY = True
        try:
            from inpaint_lama import create_inpainter

            _INPAINTER = create_inpainter()
        except Exception as exc:            # 모듈 자체가 없거나 로드 실패
            print(f"[인페인트] LaMa 초기화 실패({exc}). cv2.inpaint로 진행합니다.")
            _INPAINTER = None
    return _INPAINTER


def remove_existing_hair(image_bgr: np.ndarray, hair_mask: np.ndarray,
                         protect: np.ndarray = None,
                         inpainter=None) -> np.ndarray:
    """기존 머리 영역을 주변 색으로 메운다.

    protect 를 주면 그 영역도 함께 마스킹해서 '색을 가져오는 출처'에서 뺀다.
    지울 자리 안쪽에는 얼굴 피부가 맞닿아 있어서, 그냥 inpaint 하면 살색이
    바깥으로 밀려 나가며 머리 둘레에 살색 고리가 생긴다. 머리 덩어리 전체를
    출처에서 빼면 배경과 어깨 쪽에서만 색이 들어와 배경이 자연스럽게 이어진다.
    """
    mask_bin = (hair_mask > 30).astype(np.uint8) * 255
    if mask_bin.sum() == 0:
        return image_bgr.copy()

    # LaMa는 이미지 전체를 맥락으로 읽어 채우므로 protect 트릭이 필요 없다.
    # (오히려 머리 덩어리를 가리면 쓸 수 있는 맥락만 줄어든다.)
    if inpainter is not None:
        return inpainter(image_bgr, mask_bin)

    src_mask = mask_bin if protect is None else cv2.bitwise_or(mask_bin, protect)

    # cv2.inpaint(TELEA)는 해상도에 아주 민감하다. 3MP 이미지에 반지름 15면
    # 30초가 넘는데, 축소해서 메우면 0.2초에 끝나고 결과 차이는 눈에 안 띈다
    # (어차피 넓은 면적을 뭉개서 채우는 것이라 고주파 정보가 없다).
    h, w = image_bgr.shape[:2]
    scale = min(1.0, INPAINT_MAX_SIDE / max(h, w))
    if scale < 1.0:
        sw, sh = int(w * scale), int(h * scale)
        small = cv2.resize(image_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        smask = cv2.dilate(cv2.resize(src_mask, (sw, sh), interpolation=cv2.INTER_NEAREST),
                           np.ones((3, 3), np.uint8))
        filled = cv2.inpaint(small, smask, 5, cv2.INPAINT_TELEA)
        inpainted = cv2.resize(filled, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        inpainted = cv2.inpaint(image_bgr, src_mask, inpaintRadius=15,
                                flags=cv2.INPAINT_TELEA)

    # protect 영역까지 메워진 결과가 나오므로, 실제로 바꿀 곳만 되돌려 합친다.
    a = (cv2.GaussianBlur(mask_bin, (9, 9), 0).astype(np.float32) / 255.0)[..., None]
    return (inpainted * a + image_bgr * (1 - a)).astype(np.uint8)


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


def erase_old_hair(image_bgr: np.ndarray, residual: np.ndarray, hair_mask: np.ndarray,
                   face: FaceLandmarks, person_mask: np.ndarray = None) -> np.ndarray:
    """새 헤어가 덮지 못하는 기존 머리 자리를 지운다.

    LaMa는 배경 복원은 잘하지만, 얼굴 옆 구멍을 보면 '머리가 있어야 할 자리'로
    읽고 원래 머리를 다시 그려버린다(조건 없는 모델이라 그게 가장 그럴듯한 답).
    그래서 인물 실루엣 바깥(=배경)만 LaMa에 맡기고, 몸 위에 걸친 부분은
    cv2.inpaint 로 처리한다.
    """
    inpainter = default_inpainter()
    if inpainter is None:
        protect = cv2.bitwise_and(head_hull(hair_mask, face), cv2.bitwise_not(residual))
        return remove_existing_hair(image_bgr, residual, protect)

    if person_mask is None:
        # 인물 실루엣이 없으면 머리 환각을 막을 수 없으니 안전한 쪽으로.
        protect = cv2.bitwise_and(head_hull(hair_mask, face), cv2.bitwise_not(residual))
        return remove_existing_hair(image_bgr, residual, protect)

    # 두 방식을 마스크로 잘라 이어 붙이면 인물 실루엣을 따라 윤곽선이 남는다.
    # (SelfieSegmentation 경계가 거칠고, 두 채움의 질감도 다르다.)
    # 그래서 각각 전체 영역에 대해 채운 뒤, 부드러운 인물 마스크로 가중 합성한다.
    by_lama = remove_existing_hair(image_bgr, residual, None, inpainter)
    protect = cv2.bitwise_and(head_hull(hair_mask, face), cv2.bitwise_not(residual))
    by_cv2 = remove_existing_hair(image_bgr, residual, protect)

    w = cv2.GaussianBlur(person_mask.astype(np.float32) / 255.0, (0, 0), 12.0)
    w = np.clip(w, 0.0, 1.0)[..., None]        # 1에 가까울수록 몸 → cv2 쪽
    return (by_cv2 * w + by_lama * (1 - w)).astype(np.uint8)


def composite_hairstyle(
    image_bgr: np.ndarray,
    face: FaceLandmarks,
    hair_mask: np.ndarray,
    style_rgba: np.ndarray,
    style_anchors: np.ndarray,
    person_mask: np.ndarray = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """전체 합성 파이프라인. (결과 이미지, 워핑된 스타일 RGBA)를 반환."""
    warped = warp_hairstyle(style_rgba, style_anchors, face)

    # 기존 머리 전체를 inpaint 하면, 새 헤어가 덮어버릴 영역까지 문질러
    # 놓게 된다. 새 헤어보다 원래 머리가 크면 그 차이만큼 뭉갠 자국이
    # 배경에 남는다. 그래서 '새 헤어가 안 덮는 부분'만 지운다.
    covered = (warped[:, :, 3] > 128).astype(np.uint8) * 255
    # 알파 경계는 블렌딩으로 반투명해지므로, 덮였다고 본 영역을 조금 깎아
    # 그 언저리도 함께 지운다(안 그러면 경계에 원래 머리가 비친다).
    covered = cv2.erode(covered, np.ones((9, 9), np.uint8))
    residual = cv2.bitwise_and(hair_mask, cv2.bitwise_not(covered))

    base = erase_old_hair(image_bgr, residual, hair_mask, face, person_mask)
    result = blend(base, warped)
    return result, warped
