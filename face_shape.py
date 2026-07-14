"""
얼굴 랜드마크 기반 얼굴형 분류기 (다항 로지스틱회귀).

분류 카테고리: oval(계란형), round(둥근형), square(각진형),
long(긴 얼굴형), heart(하트형)

라벨링된 얼굴 사진 4,053장으로 학습했으며, 학습에 쓰지 않은 812장에서
정확도 54.6%를 기록했습니다 (5종 무작위 추측 = 20%).

학습된 계수는 아래 상수에 그대로 박아두었기 때문에 별도 모델 파일이나
학습 라이브러리 없이 numpy만으로 추론합니다. 재학습이 필요하면 특징 추출
로직(compute_features)과 동일한 순서로 데이터를 뽑아 다시 적합시킨 뒤
MODEL_* 상수를 교체하면 됩니다.

알려진 한계:
  - 정면 사진 기준입니다. 가로 폭 특징을 쓰기 때문에 고개가 돌아간(yaw)
    사진에서는 폭이 왜곡되어 정확도가 떨어집니다.
  - 얼굴형 라벨 자체가 주관적이라 정답 데이터에도 노이즈가 있습니다.
  - diamond(다이아몬드형)는 학습 데이터에 라벨이 없어 제외했습니다.
"""
from dataclasses import dataclass

import numpy as np

from landmarks import FaceLandmarks


@dataclass
class FaceMetrics:
    face_length: float
    cheekbone_width: float
    jaw_width: float
    forehead_width: float
    length_to_width: float
    jaw_to_cheek: float
    forehead_to_cheek: float


def compute_metrics(face: FaceLandmarks) -> FaceMetrics:
    def dist(a, b):
        return float(np.linalg.norm(face.get(a) - face.get(b)))

    face_length = dist("forehead_top", "chin")
    cheekbone_width = dist("left_cheekbone", "right_cheekbone")
    jaw_width = dist("left_gonion", "right_gonion")
    forehead_width = dist("left_forehead", "right_forehead")

    return FaceMetrics(
        face_length=face_length,
        cheekbone_width=cheekbone_width,
        jaw_width=jaw_width,
        forehead_width=forehead_width,
        length_to_width=face_length / cheekbone_width,
        jaw_to_cheek=jaw_width / cheekbone_width,
        forehead_to_cheek=forehead_width / cheekbone_width,
    )


# 얼굴 윤곽선을 위에서 아래로 훑는 좌우 대칭 랜드마크 쌍. 각 쌍의 폭을 재면
# 세로 위치별 폭 변화, 즉 얼굴 윤곽의 형태가 숫자로 남는다.
CONTOUR_PAIRS = [
    (103, 332), (54, 284), (21, 251), (162, 389), (127, 356),
    (234, 454), (93, 323), (132, 361), (58, 288), (172, 397),
    (136, 365), (150, 379),
]

# --- 아래 상수는 학습 결과물이다. 손으로 고치지 말 것. ---
FEATURE_NAMES = [f"w{i}" for i in range(len(CONTOUR_PAIRS))] + ["length_to_width", "chin_angle"]
FEATURE_MEAN = np.array([
    0.72061, 0.856795, 0.94089, 0.985119, 0.999721, 0.989167, 0.971959,
    0.935862, 0.871049, 0.780094, 0.675384, 0.541836, 1.177109, 166.606276,
])
FEATURE_STD = np.array([
    0.018465, 0.017384, 0.012955, 0.007546, 0.001237, 0.006797, 0.013555,
    0.019112, 0.022818, 0.023489, 0.021905, 0.01849, 0.052446, 2.270574,
])
FACE_SHAPES = ["heart", "long", "oval", "round", "square"]
MODEL_WEIGHTS = np.array([
    [-0.4807, 0.1046, -0.258, 0.5441, 0.09],      # w0
    [0.6957, -0.3947, -0.0234, -0.6741, 0.3966],  # w1
    [0.7626, -0.505, 0.304, -0.6356, 0.074],      # w2
    [-0.9987, 0.9444, -0.1332, 0.6674, -0.4798],  # w3
    [0.094, -0.3429, -0.0262, 0.0476, 0.2275],    # w4
    [0.34, 0.5224, 0.3277, -0.4027, -0.7874],     # w5
    [-0.9153, 0.9162, 0.0956, 0.7802, -0.8768],   # w6
    [0.7326, -1.4539, -0.0685, 0.0256, 0.7644],   # w7
    [0.6031, -0.9545, -0.2918, -0.0887, 0.732],   # w8
    [-1.0885, 0.0623, -0.4698, 0.6296, 0.8664],   # w9
    [-0.7402, 0.1519, -0.2397, -0.1633, 0.9913],  # w10
    [0.7154, 0.6765, 0.2346, -0.5926, -1.0339],   # w11
    [-0.0546, 2.0985, 0.0971, -1.4617, -0.6794],  # length_to_width
    [-1.1579, -0.5909, -0.1375, 0.6488, 1.2376],  # chin_angle
])
MODEL_BIAS = np.array([0.2444, -0.5806, 0.6947, 0.0289, -0.3874])


def compute_features(face: FaceLandmarks) -> np.ndarray:
    """모델 입력 특징 14개를 계산합니다.

    학습 때와 순서/정의가 정확히 일치해야 하므로 이 함수를 바꾸면 재학습이 필요합니다.
    """
    pts = face.points
    top, chin = pts[10], pts[152]
    face_length = float(np.linalg.norm(top - chin))
    widths = [float(np.linalg.norm(pts[a] - pts[b])) for a, b in CONTOUR_PAIRS]
    max_w = max(widths)

    # 폭을 최대폭으로 나눠 정규화하면 얼굴 크기/촬영 거리에 무관한 형태 서명이 된다.
    feats = [w / max_w for w in widths]
    feats.append(face_length / max_w)

    # 턱 끝의 뾰족함(각도가 작을수록 뾰족): heart/square를 가르는 데 기여한다.
    v1, v2 = pts[148] - chin, pts[377] - chin
    cos = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9))
    feats.append(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
    return np.array(feats)


def classify_face_shape(face: FaceLandmarks) -> tuple[str, FaceMetrics, dict]:
    """얼굴형을 분류합니다.

    Returns: (얼굴형 이름, 계산된 메트릭, 얼굴형별 확률 딕셔너리)
    """
    z = (compute_features(face) - FEATURE_MEAN) / FEATURE_STD
    logits = z @ MODEL_WEIGHTS + MODEL_BIAS
    e = np.exp(logits - logits.max())
    probs = e / e.sum()

    scores = {shape: float(p) for shape, p in zip(FACE_SHAPES, probs)}
    best_shape = max(scores, key=scores.get)
    return best_shape, compute_metrics(face), scores


FACE_SHAPE_KOREAN = {
    "oval": "계란형",
    "round": "둥근형",
    "square": "각진형",
    "long": "긴 얼굴형",
    "heart": "하트형",
}
