"""
공통 얼굴 랜드마크 유틸리티.

mediapipe의 레거시 solutions API(mp.solutions.face_mesh)를 사용합니다.
이 API는 모델 파일이 파이썬 패키지 안에 내장되어 있어 별도 다운로드 없이
오프라인으로 동작합니다 (mediapipe>=0.10.9 에서 확인됨. 0.10.1x 이후 일부
버전은 solutions API가 빠져 있을 수 있으니 requirements.txt의 버전을 유지하세요).
"""
from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

# FACEMESH_FACE_OVAL 엣지 집합을 얼굴 윤곽을 따라 도는 순서 있는 폐곡선으로 변환한 결과.
FACE_OVAL_ORDER = [
    10, 109, 67, 103, 54, 21, 162, 127, 234, 93, 132, 58, 172, 136, 150, 149,
    176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454, 356, 389,
    251, 284, 332, 297, 338,
]

# 얼굴형 분류/합성 앵커에 사용하는 주요 랜드마크 인덱스.
#
# 괄호 안 높이(%)는 이마 상단(10)을 0%, 턱 끝(152)을 100%로 본 얼굴 윤곽선상의 위치.
# 얼굴 최대 폭은 30~40% 구간에 나타나므로, 이마/턱 폭은 그 구간을 벗어난 지점에서
# 재야 광대 폭과 구분되는 값이 나온다.
IDX = {
    "forehead_top": 10,      # 이마 중앙 상단(헤어라인 부근)
    "chin": 152,             # 턱 끝
    "left_temple": 127,      # 왼쪽 관자놀이 (30%) — 헤어 합성 앵커 전용
    "right_temple": 356,     # 오른쪽 관자놀이 (30%) — 헤어 합성 앵커 전용
    "left_forehead": 54,     # 왼쪽 이마 폭 지점 (9%)
    "right_forehead": 284,   # 오른쪽 이마 폭 지점 (9%)
    "left_cheekbone": 234,   # 왼쪽 광대(얼굴 최대 폭 지점) (39%)
    "right_cheekbone": 454,  # 오른쪽 광대 (39%)
    "left_gonion": 172,      # 왼쪽 아래턱 각 (75%)
    "right_gonion": 397,     # 오른쪽 아래턱 각 (75%)
    "left_jaw": 58,          # 왼쪽 아래 볼 (67%)
    "right_jaw": 288,        # 오른쪽 아래 볼 (67%)
    "nose_tip": 1,
    "left_eye_outer": 33,
    "right_eye_outer": 263,
}


@dataclass
class FaceLandmarks:
    points: np.ndarray  # (N, 2) float32, 픽셀 좌표
    image_w: int
    image_h: int

    def get(self, name: str) -> np.ndarray:
        return self.points[IDX[name]]

    @property
    def face_oval_polygon(self) -> np.ndarray:
        return self.points[FACE_OVAL_ORDER].astype(np.int32)


class FaceMeshDetector:
    def __init__(self, static_image_mode: bool = True, max_num_faces: int = 1):
        self._fm = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=static_image_mode,
            max_num_faces=max_num_faces,
            refine_landmarks=True,
            min_detection_confidence=0.5,
        )

    def detect(self, image_bgr: np.ndarray) -> Optional[FaceLandmarks]:
        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        result = self._fm.process(rgb)
        if not result.multi_face_landmarks:
            return None
        lm = result.multi_face_landmarks[0].landmark
        pts = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)
        return FaceLandmarks(points=pts, image_w=w, image_h=h)

    def close(self):
        self._fm.close()
