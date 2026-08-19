# -*- coding: utf-8 -*-
"""
원본 사진에서 '기존 머리카락 영역'을 마스킹하는 모듈.

1순위: MediaPipe Tasks 의 헤어 세그멘테이션 모델 (.tflite)
       - hair_segmenter.tflite        : 배경(0) / 머리카락(1)
       - selfie_multiclass_256x256.tflite : 배경(0)/머리카락(1)/몸피부(2)/얼굴피부(3)/옷(4)/기타(5)
       모델 파일은 최초 1회만 받아두면 이후 오프라인으로 동작합니다.

2순위(폴백): 모델 파일이 없으면 기존 휴리스틱
       (SelfieSegmentation 실루엣 ∩ 머리영역 폴리곤 − 얼굴 타원)

모델 다운로드 (한 번만):
    https://storage.googleapis.com/mediapipe-models/image_segmenter/hair_segmenter/float32/latest/hair_segmenter.tflite
    → models/hair_segmenter.tflite 로 저장

버전 메모: mediapipe 0.10.9 에서 solutions(FaceMesh)와 tasks(ImageSegmenter)가
모두 동작하는 것을 확인했습니다. requirements.txt 의 핀을 바꿀 필요가 없습니다.
"""
import os

import cv2
import mediapipe as mp
import numpy as np

from landmarks import FaceLandmarks

DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "hair_segmenter.tflite")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
    "hair_segmenter/float32/latest/hair_segmenter.tflite"
)


# ─────────────────────────────────────────────────────────────
# 1순위: MediaPipe Tasks 헤어 세그멘테이션
# ─────────────────────────────────────────────────────────────
class HairSegmenter:
    """머리카락 전용 세그멘테이션 모델 래퍼.

    hair_segmenter / selfie_multiclass 어느 쪽을 넣어도 동작하도록
    모델이 신고하는 라벨에서 hair 채널을 찾아 씁니다.
    """

    def __init__(self, model_path: str = DEFAULT_MODEL_PATH):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"모델 파일이 없습니다: {model_path}\n다음에서 받아 저장하세요:\n  {MODEL_URL}"
            )
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        # model_asset_path 는 Windows 절대경로(C:\...)를 상대경로로 오인해
        # site-packages 아래에 이어붙인다("...site-packages/c:\...", errno=22).
        # 바이트로 직접 넘기면 경로 해석을 아예 거치지 않는다.
        with open(model_path, "rb") as f:
            model_bytes = f.read()

        options = vision.ImageSegmenterOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=model_bytes),
            output_category_mask=True,
        )
        self._seg = vision.ImageSegmenter.create_from_options(options)

        # 모델이 신고하는 카테고리에서 hair 위치를 찾는다. 못 찾으면 1번(두 모델 공통).
        self._hair_idx = 1
        try:
            labels = [str(x).lower() for x in self._seg.labels]
            for i, name in enumerate(labels):
                if "hair" in name:
                    self._hair_idx = i
                    break
        except Exception:
            pass

    def hair_mask(self, image_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self._seg.segment(mp_image)
        category = result.category_mask.numpy_view()
        mask = (category == self._hair_idx).astype(np.uint8) * 255
        # 모델 출력 해상도가 입력과 다를 수 있어 원본 크기로 맞춘다.
        h, w = image_bgr.shape[:2]
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        return mask

    def close(self):
        self._seg.close()


# ─────────────────────────────────────────────────────────────
# 2순위: 기존 휴리스틱 (모델 파일이 없을 때)
# ─────────────────────────────────────────────────────────────
class SelfieSegmenter:
    def __init__(self):
        self._seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)

    def person_mask(self, image_bgr: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        result = self._seg.process(rgb)
        return (result.segmentation_mask > threshold).astype(np.uint8) * 255

    def close(self):
        self._seg.close()


def _face_oval_mask(face: FaceLandmarks) -> np.ndarray:
    mask = np.zeros((face.image_h, face.image_w), dtype=np.uint8)
    cv2.fillPoly(mask, [face.face_oval_polygon], 255)
    return mask


def _head_region_mask(face: FaceLandmarks, top_extend_ratio: float = 0.9,
                      side_extend_ratio: float = 0.18) -> np.ndarray:
    """이마 위쪽 헤어 볼륨까지 포함하도록 얼굴 타원을 위/좌우로 확장한 영역."""
    oval = face.face_oval_polygon.astype(np.float32)
    face_length = float(np.linalg.norm(face.get("forehead_top") - face.get("chin")))
    center_x = float(oval[:, 0].mean())
    top_y = float(face.get("forehead_top")[1])

    extended = oval.copy()
    for i, (x, y) in enumerate(oval):
        if y <= top_y + face_length * 0.15:
            extended[i, 1] = y - face_length * top_extend_ratio
        extended[i, 0] = x + (x - center_x) * side_extend_ratio

    mask = np.zeros((face.image_h, face.image_w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(extended.astype(np.int32)), 255)
    return mask


def _heuristic_hair_mask(image_bgr: np.ndarray, face: FaceLandmarks,
                         segmenter: SelfieSegmenter) -> np.ndarray:
    person = segmenter.person_mask(image_bgr)
    hair = cv2.bitwise_and(person, _head_region_mask(face))
    hair = cv2.bitwise_and(hair, cv2.bitwise_not(_face_oval_mask(face)))
    kernel = np.ones((5, 5), np.uint8)
    hair = cv2.morphologyEx(hair, cv2.MORPH_OPEN, kernel)
    return cv2.GaussianBlur(hair, (9, 9), 0)


# ─────────────────────────────────────────────────────────────
# 후처리
# ─────────────────────────────────────────────────────────────
def _keep_components_near_head(mask: np.ndarray, face: FaceLandmarks) -> np.ndarray:
    """머리 근처에 닿지 않는 조각(어두운 옷 등 오검출)만 제거한다.

    긴 머리가 좌우로 갈라져 두 덩어리가 되는 경우가 있어 '가장 큰 덩어리만'
    남기면 한쪽이 날아간다. 그래서 크기가 아니라 '머리 영역과 겹치는가'로 거른다.
    """
    if face is None:
        return mask
    head = cv2.dilate(_head_region_mask(face), np.ones((15, 15), np.uint8))
    n, labels = cv2.connectedComponents((mask > 127).astype(np.uint8))
    if n <= 2:
        return mask
    out = np.zeros_like(mask)
    for i in range(1, n):
        comp = labels == i
        if (comp & (head > 0)).any():
            out[comp] = 255
    return out if out.any() else mask


def estimate_hair_mask(image_bgr: np.ndarray, face: FaceLandmarks,
                       segmenter, clean: bool = True) -> np.ndarray:
    """0/255 단일 채널 헤어 마스크를 반환합니다.

    segmenter 가 HairSegmenter 면 모델 추론을, SelfieSegmenter 면 휴리스틱을 씁니다.
    시그니처는 기존과 같아서 main.py 는 생성자 한 줄만 바꾸면 됩니다.
    """
    if isinstance(segmenter, HairSegmenter):
        mask = segmenter.hair_mask(image_bgr)
        if clean:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            mask = _keep_components_near_head(mask, face)
            mask = cv2.GaussianBlur(mask, (5, 5), 0)
        return mask
    return _heuristic_hair_mask(image_bgr, face, segmenter)


def create_segmenter(model_path: str = DEFAULT_MODEL_PATH, verbose: bool = True):
    """모델이 있으면 HairSegmenter, 없으면 휴리스틱용 SelfieSegmenter 를 돌려준다."""
    try:
        seg = HairSegmenter(model_path)
        if verbose:
            print(f"[헤어 마스크] 모델 사용: {model_path}")
        return seg
    except FileNotFoundError:
        if verbose:
            print("[헤어 마스크] 모델 파일이 없어 휴리스틱으로 동작합니다.")
            print(f"             정확도를 높이려면 받아두세요: {MODEL_URL}")
        return SelfieSegmenter()
