"""
원본 사진에서 '기존 머리카락 영역'을 근사적으로 마스킹하는 모듈.

정석적인 방법은 BiSeNet 계열의 얼굴/헤어 파싱(segmentation) 모델을 쓰는 것이지만,
그런 모델 가중치는 보통 외부 호스팅(Google Cloud Storage, HuggingFace 등)에서
받아와야 합니다. 이 프로젝트가 도는 환경은 외부 네트워크가 PyPI 외에는 막혀 있어
가중치를 내려받을 수 없었기 때문에, 여기서는 아래 두 가지를 조합한 '휴리스틱' 마스크로
대체했습니다.

  1) mediapipe SelfieSegmentation (레거시 solutions API, 오프라인 동작) 으로
     사람(전경) 실루엣을 얻는다.
  2) FaceMesh 랜드마크로 얼굴 타원(피부 영역) 폴리곤과, 이마 위쪽으로 확장한
     '머리 영역' 폴리곤을 만든다.
  3) hair_mask = 사람 실루엣 ∩ 머리 영역 폴리곤 − 얼굴 타원(피부) 폴리곤

실제 서비스로 넘어갈 때는 이 모듈의 `estimate_hair_mask` 함수만 실제 헤어
세그멘테이션 모델 호출로 교체하면 나머지 파이프라인(compositor, main)은
그대로 재사용할 수 있도록 인터페이스를 분리해 뒀습니다.
"""
import cv2
import mediapipe as mp
import numpy as np

from landmarks import FaceLandmarks


class SelfieSegmenter:
    def __init__(self):
        self._seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)

    def person_mask(self, image_bgr: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        result = self._seg.process(rgb)
        mask = (result.segmentation_mask > threshold).astype(np.uint8) * 255
        return mask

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
    face_width = float(np.linalg.norm(face.get("left_cheekbone") - face.get("right_cheekbone")))
    center_x = float(oval[:, 0].mean())
    top_y = float(face.get("forehead_top")[1])

    extended = oval.copy()
    for i, (x, y) in enumerate(oval):
        # 얼굴 상단부(윗쪽 절반) 포인트들만 위로 끌어올려서 두상/헤어 영역을 만든다.
        if y <= top_y + face_length * 0.15:
            pull_up = face_length * top_extend_ratio
            extended[i, 1] = y - pull_up
        # 좌우로도 살짝 확장해서 옆머리 볼륨 공간 확보.
        dx = x - center_x
        extended[i, 0] = x + dx * side_extend_ratio

    mask = np.zeros((face.image_h, face.image_w), dtype=np.uint8)
    hull = cv2.convexHull(extended.astype(np.int32))
    cv2.fillConvexPoly(mask, hull, 255)
    return mask


def estimate_hair_mask(image_bgr: np.ndarray, face: FaceLandmarks,
                        segmenter: SelfieSegmenter) -> np.ndarray:
    """0/255 단일 채널 헤어 마스크(근사치)를 반환합니다."""
    person = segmenter.person_mask(image_bgr)
    head_region = _head_region_mask(face)
    face_skin = _face_oval_mask(face)

    hair = cv2.bitwise_and(person, head_region)
    hair = cv2.bitwise_and(hair, cv2.bitwise_not(face_skin))

    # 노이즈 제거 + 경계 부드럽게
    kernel = np.ones((5, 5), np.uint8)
    hair = cv2.morphologyEx(hair, cv2.MORPH_OPEN, kernel)
    hair = cv2.GaussianBlur(hair, (9, 9), 0)
    return hair
