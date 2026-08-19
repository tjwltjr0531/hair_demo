"""헤어스타일 메타데이터와 얼굴형별 추천 매핑.

스타일 키는 K-hairstyle 31개 클래스의 슬러그(extract_hair_assets.SLUG)입니다.
개별 사진(khair_f_hush_01 …)이 아니라 '스타일 종류' 단위로 추천하고,
실제로 어떤 사진을 쓸지는 main.py의 StyleLibrary가 고릅니다.
"""

# 슬러그 → 한글 이름. 이름은 K-hairstyle 클래스명 그대로입니다.
STYLE_INFO = {
    # ── 여성 계열 ────────────────────────────────────────────
    "hush": {"label": "허쉬컷", "reason": "얼굴 옆선을 감싸는 층으로 윤곽을 부드럽게 정리합니다."},
    "etc_layered": {"label": "레이어드", "reason": "층을 내어 얼굴 하단 라인을 갸름하게 보이도록 다듬어줍니다."},
    "one_length": {"label": "원랭스", "reason": "일자 라인으로 단정하고 차분한 인상을 만듭니다."},
    "bob": {"label": "보브", "reason": "턱선 길이의 단정한 컷으로 하관 라인을 정리해 보여줍니다."},
    "short_danbal": {"label": "숏단발", "reason": "턱선 위에서 끝나 목선을 길어 보이게 합니다."},
    "air": {"label": "에어", "reason": "가벼운 시스루 뱅으로 이마를 자연스럽게 덮어줍니다."},
    "body": {"label": "바디펌", "reason": "굵은 웨이브 볼륨으로 각진 윤곽을 부드럽게 풀어줍니다."},
    "build": {"label": "빌드펌", "reason": "뿌리 볼륨을 살려 머리 전체를 풍성해 보이게 합니다."},
    "hippie": {"label": "히피펌", "reason": "잔웨이브가 얼굴 옆선을 자연스럽게 가려줍니다."},
    "misty": {"label": "미스티", "reason": "끝단 컬로 턱선 주변에 볼륨을 더합니다."},
    "bonnie": {"label": "보니", "reason": "둥근 실루엣으로 부드러운 인상을 만듭니다."},
    "pleats": {"label": "플리츠", "reason": "규칙적인 주름 컬로 잔잔한 볼륨을 냅니다."},
    "leaf": {"label": "리프", "reason": "끝이 가벼워 얼굴 아래쪽을 무겁지 않게 합니다."},
    "loop": {"label": "루프", "reason": "동그란 컬로 발랄한 인상을 줍니다."},
    "baby": {"label": "베이비", "reason": "짧은 앞머리로 이마를 드러내지 않고 정리합니다."},
    "tassel": {"label": "테슬", "reason": "끝을 가늘게 흘려 답답하지 않게 마무리합니다."},
    "as": {"label": "애즈", "reason": "차분한 흐름으로 단정하게 떨어집니다."},
    "shadow": {"label": "쉐도우", "reason": "겹을 어긋나게 내어 입체감을 만듭니다."},
    "female_short": {"label": "여자 숏컷", "reason": "정수리 볼륨으로 세로 길이를 강조해 얼굴이 갸름해 보입니다."},
    "etc_female": {"label": "기타 여성 스타일", "reason": ""},
    # ── 남성 계열 ────────────────────────────────────────────
    "dandy": {"label": "댄디", "reason": "이마를 살짝 덮어 단정하고 부드러운 인상을 만듭니다."},
    "regent": {"label": "리젠트", "reason": "앞머리를 올려 이마를 드러내고 시원한 인상을 줍니다."},
    "pomade": {"label": "포마드", "reason": "넘긴 스타일로 얼굴 세로 길이를 강조합니다."},
    "comma": {"label": "쉼표머리", "reason": "옆으로 흐르는 앞머리가 이마 폭을 좁혀 보이게 합니다."},
    "spin_swallow": {"label": "스핀스왈로", "reason": "정수리 흐름을 살려 볼륨을 만듭니다."},
    "seethrough_dandy": {"label": "시스루댄디", "reason": "가벼운 앞머리로 답답하지 않게 이마를 덮습니다."},
    "oneblock_dandy": {"label": "원블럭댄디", "reason": "옆을 정리해 얼굴선을 또렷하게 보이게 합니다."},
    "soft_twoblock_dandy": {"label": "소프트투블럭댄디", "reason": "옆 볼륨을 줄여 얼굴이 작아 보이게 합니다."},
    "male_short": {"label": "남자 숏컷", "reason": "짧게 정리해 이목구비를 또렷하게 보여줍니다."},
    "garma": {"label": "가르마", "reason": "가르마로 이마를 비대칭 분할해 균형을 잡아줍니다."},
    "etc_male": {"label": "기타 남성 스타일", "reason": ""},
}

# 얼굴형 -> 추천 스타일 우선순위.
#
# ※ 주의: 아래 매핑은 일반적인 스타일링 가이드를 참고한 '초안'입니다.
#    실제 서비스에 쓰려면 헤어 디자이너 검수를 받거나 사용자 피드백 데이터로
#    보정해야 합니다. 근거 데이터가 있는 값이 아닙니다.
#
# 성별로 나눠둔 이유: 에셋이 assets/khair/{female,male} 로 분리돼 있어서
# 추천 목록도 같은 축으로 맞춰야 실제 보유 에셋과 맞물립니다.
FACE_SHAPE_RECOMMENDATIONS = {
    "female": {
        # 둥근형: 세로 길이를 살리는 층/길이
        "round": ["etc_layered", "hush", "one_length", "air"],
        # 각진형: 곡선으로 턱 각을 풀어줌
        "square": ["body", "hippie", "hush", "misty"],
        # 긴 얼굴형: 앞머리로 길이를 분할하고 가로 볼륨
        "long": ["air", "bob", "short_danbal", "pleats"],
        # 하트형: 좁은 턱 주변에 볼륨
        "heart": ["bob", "misty", "one_length", "hush"],
        # 계란형: 비율이 이미 균형 잡혀 선택지가 넓음
        "oval": ["one_length", "hush", "bob", "etc_layered"],
    },
    "male": {
        "round": ["pomade", "regent", "spin_swallow"],
        "square": ["dandy", "soft_twoblock_dandy", "comma"],
        "long": ["male_short", "comma", "dandy"],
        "heart": ["dandy", "seethrough_dandy", "oneblock_dandy"],
        "oval": ["dandy", "pomade", "male_short"],
    },
}


def recommend(face_shape: str, sex: str = "female") -> list[str]:
    """얼굴형에 대한 추천 스타일 슬러그 목록(우선순위 순)."""
    table = FACE_SHAPE_RECOMMENDATIONS.get(sex, FACE_SHAPE_RECOMMENDATIONS["female"])
    return table.get(face_shape, list(table.values())[0])


# 확산 모델용 영문 프롬프트.
#
# SD 인페인팅은 텍스트로 생성하므로 슬러그마다 프롬프트가 필요합니다.
# K-hairstyle 클래스명을 그대로 번역하면 모델이 못 알아듣는 것들이 있어
# (허쉬/보니/애즈 등 국내 미용실 용어), 형태를 서술하는 쪽으로 풀어 썼습니다.
# 참조 이미지(IP-Adapter)가 실제 모양을 잡아주고, 프롬프트는 방향만 겁니다.
STYLE_PROMPT = {
    "hush": "shaggy layered medium hair with wispy full bangs",
    "etc_layered": "long layered hair with soft face-framing layers",
    "one_length": "sleek one-length long hair, blunt ends",
    "bob": "chin-length blunt bob haircut",
    "short_danbal": "short bob just above the jawline",
    "air": "medium hair with airy see-through bangs",
    "body": "long hair with loose voluminous waves",
    "build": "medium hair with root volume, side part",
    "hippie": "long hair with fine crimped waves",
    "misty": "medium hair with soft curled ends",
    "bonnie": "rounded chin-length bob with inward curl",
    "pleats": "medium hair with fine uniform waves",
    "leaf": "layered short hair with tapered light ends",
    "loop": "short hair with round bouncy curls",
    "baby": "short hair with short blunt baby bangs",
    "tassel": "medium hair with thinned wispy ends",
    "as": "straight medium hair, neat and simple",
    "shadow": "layered hair with offset shaggy layers",
    "female_short": "short pixie haircut with crown volume",
    "etc_female": "medium length everyday hairstyle",
    "dandy": "men's dandy cut, soft forward fringe",
    "regent": "men's regent pompadour, hair swept back",
    "pomade": "men's slicked-back pomade hairstyle",
    "comma": "men's comma hair, side-swept curved fringe",
    "spin_swallow": "men's short cut with swirled crown",
    "seethrough_dandy": "men's dandy cut with light see-through fringe",
    "oneblock_dandy": "men's one-block cut, sides left long",
    "soft_twoblock_dandy": "men's soft two-block cut, trimmed sides",
    "male_short": "men's short crop haircut",
    "garma": "men's side-parted hairstyle",
    "etc_male": "men's everyday short hairstyle",
}

NEGATIVE_PROMPT = (
    "hat, cap, headband, hair accessory, extra head, two heads, "
    "deformed face, distorted face, changed facial features, "
    "blurry, lowres, watermark, text"
)


def prompt_for(slug: str) -> str:
    """슬러그 → 확산 모델 프롬프트."""
    base = STYLE_PROMPT.get(slug, "natural hairstyle")
    return f"a portrait photo of a person with {base}, photorealistic, natural lighting"
