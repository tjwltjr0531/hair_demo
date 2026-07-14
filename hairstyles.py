"""헤어스타일 메타데이터와 얼굴형별 추천 매핑."""

STYLE_INFO = {
    "long_layered": {
        "label": "긴 레이어드",
        "reason": "층을 내어 얼굴 하단부 라인을 갸름하게 보이도록 다듬어줍니다.",
    },
    "short_bob": {
        "label": "블런트 밥",
        "reason": "턱선 길이의 단정한 컷으로 하관 라인을 정리해 보여줍니다.",
    },
    "pixie_short": {
        "label": "픽시컷",
        "reason": "정수리 볼륨으로 세로 길이를 강조해 얼굴이 더 갸름해 보입니다.",
    },
    "side_swept_bangs_medium": {
        "label": "사이드 뱅 중단발",
        "reason": "이마 폭을 시각적으로 좁혀 균형을 잡아줍니다.",
    },
    "curtain_bangs_long": {
        "label": "커튼뱅 장발",
        "reason": "이마를 가로로 분할해 얼굴 길이를 짧아 보이게 합니다.",
    },
    "long_straight": {
        "label": "장발 스트레이트",
        "reason": "이미 균형 잡힌 비율을 살려주는 기본 스타일입니다.",
    },
}

# 얼굴형 -> 추천 헤어스타일 우선순위 리스트.
# 실제 서비스에서는 헤어 디자이너/뷰티 에디터의 가이드라인이나 사용자 피드백
# 데이터로 이 매핑 자체를 학습/보정하는 것이 이상적입니다.
FACE_SHAPE_RECOMMENDATIONS = {
    "round": ["long_layered", "pixie_short", "side_swept_bangs_medium"],
    "square": ["side_swept_bangs_medium", "long_layered", "curtain_bangs_long"],
    "long": ["curtain_bangs_long", "short_bob", "side_swept_bangs_medium"],
    "heart": ["short_bob", "side_swept_bangs_medium", "long_layered"],
    "oval": ["long_straight", "short_bob", "pixie_short"],
}


def recommend(face_shape: str) -> list[str]:
    return FACE_SHAPE_RECOMMENDATIONS.get(face_shape, ["long_straight"])
