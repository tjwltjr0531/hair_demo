# -*- coding: utf-8 -*-
"""
K-hairstyle(hqset) → hair_demo 합성 에셋 추출기

라벨의 polygon1(머리카락)로 머리만 오려서 투명 배경 RGBA PNG를 만들고,
hair_compositor.py가 요구하는 3개 앵커(top_center / left_temple / right_temple)를
polygon2(얼굴 영역)의 기하학으로 계산해 anchors.json에 씁니다.

※ K-hairstyle 이미지는 얼굴이 통째로 마스킹돼 있어 FaceMesh 랜드마크가 잡히지 않습니다.
   그래서 랜드마크 대신 polygon2를 얼굴 대용으로 써서 앵커를 만듭니다.
   hair_compositor._target_anchor_points() 의 기하와 대응되도록 맞췄습니다.

출력은 성별로 분리된다.  <out-dir>/female/ , <out-dir>/male/ 각각에
PNG · anchors.json · catalog.csv 한 벌씩이 생기고 style_id에도 f/m 이 박힌다.
(여자부터 구현하고 남자는 나중에 붙이기 위한 분리)

사용:
  # 0) 어떤 클래스에 이미지가 풀렸는지 + sex 라벨 값이 뭔지 먼저 확인
  python extract_hair_assets.py --root "...\\0001.hqset" --scan

  # 1) 여자만, 정면 사진만, 스타일당 3장 추출  (기본값)
  python extract_hair_assets.py --root "...\\0001.hqset" --out-dir "...\\hair_demo\\assets\\khair"

  # 2) 나중에 남자만 추가로
  python extract_hair_assets.py --root "..." --out-dir "..." --sex male

  # 3) 검수용 오버레이도 같이 저장
  python extract_hair_assets.py --root "..." --out-dir "..." --debug-overlay
"""
import argparse
import collections
import csv
import json
import math
import os
import sys
import zlib

import numpy as np

try:
    import cv2
except ImportError:
    sys.exit("opencv-python 이 필요합니다:  pip install opencv-python")

from imgio import imread_u, imwrite_u

# ─────────────────────────────────────────────────────────────
# 31개 클래스 한글명 → 파일명용 슬러그
# ─────────────────────────────────────────────────────────────
SLUG = {
    "가르마": "garma", "기타남자스타일": "etc_male", "기타레이어드": "etc_layered",
    "기타여자스타일": "etc_female", "남자일반숏": "male_short", "댄디": "dandy",
    "루프": "loop", "리젠트": "regent", "리프": "leaf", "미스티": "misty",
    "바디": "body", "베이비": "baby", "보니": "bonnie", "보브": "bob",
    "빌드": "build", "소프트투블럭댄디": "soft_twoblock_dandy", "숏단발": "short_danbal",
    "쉐도우": "shadow", "쉼표": "comma", "스핀스왈로": "spin_swallow",
    "시스루댄디": "seethrough_dandy", "애즈": "as", "에어": "air",
    "여자일반숏": "female_short", "원랭스": "one_length", "원블럭댄디": "oneblock_dandy",
    "테슬": "tassel", "포마드": "pomade", "플리츠": "pleats", "허쉬": "hush",
    "히피": "hippie",
}

# ─────────────────────────────────────────────────────────────
# 성별
# 라벨 sex 값의 표기가 데이터셋 배포본마다 달라서 넓게 받는다.
# 인식 못 한 값은 임의로 추측하지 않고 'unknown'으로 따로 센다(--scan에서 실제 값 확인).
# ─────────────────────────────────────────────────────────────
SEX_ALIASES = {
    "female": {"여", "여자", "여성", "female", "f", "woman", "w"},
    "male":   {"남", "남자", "남성", "male", "m", "man"},
}
SEX_SLUG = {"female": "f", "male": "m", "unknown": "x"}

# hair_compositor._target_anchor_points() 와 맞춘 상수
TOP_LIFT = 0.35      # 이마 위로 face_length * 0.35 만큼 올린 지점이 top_center
TEMPLE_AT = 0.30     # 관자놀이(landmark 127/356)는 얼굴 높이의 약 30% 지점


def normalize_sex(raw):
    """sex 라벨 → 'female' / 'male' / 'unknown'."""
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return "unknown"
    s = str(raw).strip().lower()
    for sex, names in SEX_ALIASES.items():
        if s in names:
            return sex
    return "unknown"


def sex_key(raw):
    """--scan 집계용 표시 문자열. NaN은 객체마다 달라서 별도 처리."""
    if isinstance(raw, float) and math.isnan(raw):
        return "NaN"
    return repr(raw)


# ─────────────────────────────────────────────────────────────
# 라벨 파싱
# ─────────────────────────────────────────────────────────────
def load_label(path):
    """comment 필드에 NaN 리터럴이 있어 표준 JSON이 아님. Python json은 허용."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def parse_polys(raw):
    """polygon1/2는 문자열로 한 번 더 감싼 JSON(이중 인코딩)."""
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return []
    if isinstance(raw, str):
        s = raw.strip()
        if not s or s.lower() == "nan":
            return []
        raw = json.loads(s)
    out = []
    for ring in raw:
        pts = [(float(p["x"]), float(p["y"])) for p in ring]
        if len(pts) >= 3:
            out.append(np.array(pts, dtype=np.float32))
    return out


def build_image_index(roots):
    """이미지 트리를 훑어 '파일명 → 전체경로' 색인을 만든다.

    원천(이미지) zip과 라벨링 zip을 따로 풀면 이미지가 라벨과 다른 트리에 놓인다.
    게다가 윈도우 탐색기로 풀면 UTF-8 폴더명이 CP949로 깨져서('0001.가르마' →
    '0001.媛瑜대쭏') 경로를 맞춰 짜는 게 불안정하다.
    다행히 jpg 파일명은 데이터셋 전체에서 고유하므로 파일명만으로 찾으면
    폴더명이 깨져 있든 말든 상관없다.
    """
    index = {}
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        for dirpath, _dirs, files in os.walk(root):
            for fn in files:
                if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                    index.setdefault(fn.lower(), os.path.join(dirpath, fn))
    return index


IMAGE_EXTS = (".jpg", ".JPG", ".jpeg", ".png")


def candidate_names(json_path, label):
    """라벨 하나에 대응할 수 있는 이미지 파일명 후보들.

    배포본에 따라 규칙이 섞여 있다.
      · AP058337_031.json → AP058337-031.jpg   (밑줄을 하이픈으로)
      · DSS440583_003.json → DSS440583_003.JPG (밑줄 그대로, 확장자 대문자)
    게다가 후자는 라벨의 filename 필드가 'DSS440583-003.JPG'로 적혀 있어
    디스크의 실제 이름과 다르다. 그래서 필드를 믿지 않고 둘 다 시도한다.
    """
    stem = os.path.splitext(os.path.basename(json_path))[0]
    names = []
    if label.get("filename"):
        names.append(str(label["filename"]))
    names.append(stem[::-1].replace("_", "-", 1)[::-1] + ".jpg")   # 하이픈형
    names.append(stem + ".jpg")                                    # 밑줄형
    return names


def image_for(json_path, label, index=None):
    """라벨에 대응하는 이미지 경로. 같은 폴더 → 파일명 색인 순으로 찾는다."""
    d = os.path.dirname(json_path)
    names = candidate_names(json_path, label)

    for name in names:
        stem = os.path.splitext(name)[0]
        for ext in IMAGE_EXTS:
            cand = os.path.join(d, stem + ext)
            if os.path.exists(cand):
                return cand
    if index:
        for name in names:
            hit = index.get(name.lower())
            if hit:
                return hit
    return ""


# ─────────────────────────────────────────────────────────────
# 앵커 계산 (랜드마크 없이 polygon2 기하로)
# ─────────────────────────────────────────────────────────────
def poly_x_span_at(poly, y):
    """폴리곤을 수평선 y로 잘랐을 때의 좌/우 교점. 없으면 None."""
    xs = []
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 - y) * (y2 - y) <= 0 and y1 != y2:
            t = (y - y1) / (y2 - y1)
            xs.append(x1 + t * (x2 - x1))
    if len(xs) < 2:
        return None
    return min(xs), max(xs)


def compute_anchors(face_polys, top_lift=None, temple_widen=1.0):
    """polygon2(얼굴)에서 top_center / left_temple / right_temple 를 만든다.

    polygon2는 '마스킹된 얼굴' 영역이라 상단이 실제 헤어라인(landmark 10)보다
    아래에 있다. 그대로 쓰면 앵커 삼각형이 실제보다 작아져서 합성 시 헤어가
    과도하게 확대된다. top_lift / temple_widen 으로 보정한다.
    """
    if top_lift is None:
        top_lift = TOP_LIFT
    if not face_polys:
        return None
    face = max(face_polys, key=lambda p: cv2.contourArea(p.astype(np.float32)))
    min_y = float(face[:, 1].min())
    max_y = float(face[:, 1].max())
    face_len = max_y - min_y
    if face_len <= 1:
        return None
    cx = float(face[:, 0].mean())

    span = poly_x_span_at(face, min_y + face_len * TEMPLE_AT)
    if span is None:
        span = (float(face[:, 0].min()), float(face[:, 0].max()))
    lx, rx = span
    mid = (lx + rx) / 2.0
    lx = mid + (lx - mid) * temple_widen
    rx = mid + (rx - mid) * temple_widen
    ty = min_y + face_len * TEMPLE_AT

    return {
        "top_center": [cx, min_y - face_len * top_lift],
        "left_temple": [lx, ty],
        "right_temple": [rx, ty],
        "_face_len": face_len,
    }


# ─────────────────────────────────────────────────────────────
# 컷아웃 생성
# ─────────────────────────────────────────────────────────────
def make_cutout(img_bgr, hair_polys, anchors, face_polys=None,
                pad=0.06, feather=6, face_mode="cut",
                fade_ratio=0.35, fade_gamma=2.2, fade_noise=0.25, seed=0):
    """머리 영역만 남긴 RGBA + 앵커를 크롭 좌표계로 옮긴 값을 반환."""
    h, w = img_bgr.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    for ring in hair_polys:
        cv2.fillPoly(mask, [np.round(ring).astype(np.int32)], 255)
    if mask.sum() == 0:
        return None

    # 얼굴은 비식별화로 통째로 덧칠돼 있어 헤어 정보가 없다.
    # polygon1 ∩ polygon2 (앞머리가 마스킹면을 물고 있는 구간)는
    #   · 그냥 두면  → 살색 얼룩
    #   · 잘라내면    → 앞머리에 직선 구멍   ← 합성 시 티가 난다
    # 이라서, 주변 머리카락 텍스처로 인페인트해 메운다.
    img_bgr = img_bgr.copy()
    if face_mode != "keep" and face_polys:
        fm = np.zeros((h, w), np.uint8)
        for ring in face_polys:
            cv2.fillPoly(fm, [np.round(ring).astype(np.int32)], 255)
        overlap = cv2.bitwise_and(mask, fm)
        if overlap.sum() > 0:
            if face_mode in ("inpaint", "fade"):
                img_bgr = cv2.inpaint(
                    img_bgr, cv2.dilate(overlap, np.ones((5, 5), np.uint8)), 7,
                    cv2.INPAINT_TELEA)
            if face_mode == "fade":
                # inpaint 색은 살리되, 마스킹면 안쪽으로 갈수록 알파를 뺀다.
                # cut의 직선 절단선도, inpaint의 불투명한 사각 얼룩도 안 생긴다.
                #
                # 감쇠를 그냥 선형으로 주면 경계와 나란한 '띠'가 눈에 남는다.
                # 감마로 빨리 떨어뜨리고(fade_gamma), 깊이에 저주파 노이즈를
                # 섞어(fade_noise) 끝선을 불규칙하게 만들면 머리카락처럼 보인다.
                dist = cv2.distanceTransform(fm, cv2.DIST_L2, 5)  # 경계까지 거리
                fade_px = max(8.0, fade_ratio * float(np.sqrt(fm.sum() / 255.0)))
                t = np.clip(dist / fade_px, 0.0, 1.0)
                if fade_noise > 0:
                    rs = np.random.RandomState(seed & 0xFFFFFFFF)
                    n = rs.rand(h, w).astype(np.float32)
                    n = cv2.GaussianBlur(n, (0, 0), fade_px * 0.18)
                    n = (n - n.mean()) / (n.std() + 1e-6)
                    t = np.clip(t + n * fade_noise, 0.0, 1.0)
                t[fm == 0] = 0.0      # 마스킹면 바깥의 머리는 건드리지 않는다
                ramp = np.clip((1.0 - t) ** fade_gamma, 0.0, 1.0)
                mask = (mask.astype(np.float32) * ramp).astype(np.uint8)
                if mask.sum() == 0:
                    return None
            elif face_mode == "cut":  # 알파 0 → 합성 시 대상 얼굴이 그대로 비친다
                mask = cv2.bitwise_and(mask, cv2.bitwise_not(fm))
                if mask.sum() == 0:
                    return None

    if feather > 0:
        k = feather * 2 + 1
        mask = cv2.GaussianBlur(mask, (k, k), 0)

    ys, xs = np.where(mask > 0)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1

    # 앵커(top_center)가 머리 위로 올라가 크롭 밖으로 나갈 수 있으므로 함께 감싼다
    ax = [a[0] for a in (anchors["top_center"], anchors["left_temple"], anchors["right_temple"])]
    ay = [a[1] for a in (anchors["top_center"], anchors["left_temple"], anchors["right_temple"])]
    x0, x1 = int(min(x0, min(ax))), int(max(x1, max(ax)) + 1)
    y0, y1 = int(min(y0, min(ay))), int(max(y1, max(ay)) + 1)

    px, py = int((x1 - x0) * pad), int((y1 - y0) * pad)
    x0, y0 = max(0, x0 - px), max(0, y0 - py)
    x1, y1 = min(w, x1 + px), min(h, y1 + py)

    rgba = np.dstack([img_bgr, mask])[y0:y1, x0:x1]
    moved = {k: [float(round(float(v[0]) - x0, 2)), float(round(float(v[1]) - y0, 2))]
             for k, v in anchors.items() if not k.startswith("_")}
    return rgba, moved, (x0, y0, x1, y1)


# ─────────────────────────────────────────────────────────────
def walk_labels(root):
    for dirpath, _dirs, files in os.walk(root):
        for fn in sorted(files):
            if fn.lower().endswith(".json"):
                yield os.path.join(dirpath, fn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="0001.hqset 폴더")
    ap.add_argument("--out-dir", default="assets/khair")
    ap.add_argument("--image-root", action="append", default=[],
                    help="이미지가 라벨과 다른 트리에 있을 때 그 루트. 여러 번 지정 가능")
    ap.add_argument("--per-style", type=int, default=3)
    ap.add_argument("--angle", choices=["front", "front_slight", "all"], default="front")
    ap.add_argument("--sex", choices=["female", "male", "all"], default="female",
                    help="추출할 성별. all이면 female/male/unknown 폴더가 모두 생성됨")
    ap.add_argument("--min-hair-ratio", type=float, default=0.04,
                    help="머리 면적이 이미지의 이 비율 미만이면 버림")
    ap.add_argument("--scan", action="store_true", help="추출 없이 클래스별 이미지 존재 현황만 출력")
    ap.add_argument("--top-lift", type=float, default=0.80,
                    help="top_center를 얼굴 위로 띄우는 비율. 크게 할수록 합성 헤어가 작아짐")
    ap.add_argument("--temple-widen", type=float, default=1.25,
                    help="관자놀이 앵커 좌우 간격 배율. 크게 할수록 헤어가 좁아짐")
    ap.add_argument("--face-mode", choices=["fade", "cut", "inpaint", "keep"], default="fade",
                    help="polygon1이 마스킹된 얼굴을 물고 있는 구간 처리: "
                         "fade=인페인트+알파 감쇠(권장) / cut=투명 / "
                         "inpaint=주변 머리로 메움 / keep=그대로")
    ap.add_argument("--fade-ratio", type=float, default=0.35,
                    help="face-mode=fade에서 알파가 0이 되는 깊이. 클수록 앞머리가 길게 남음")
    ap.add_argument("--fade-gamma", type=float, default=2.2,
                    help="fade 감쇠 곡선. 1=선형, 클수록 안쪽에서 빨리 사라짐")
    ap.add_argument("--fade-noise", type=float, default=0.25,
                    help="fade 끝선을 불규칙하게 흩뜨리는 정도. 0=매끈한 띠")
    ap.add_argument("--feather", type=int, default=6,
                    help="알파 경계 부드럽게. 클수록 잘린 직선이 덜 티남")
    ap.add_argument("--debug-overlay", action="store_true")
    args = ap.parse_args()

    root = os.path.abspath(args.root)

    # os.walk()는 없는 경로에도 예외 없이 빈 결과를 준다.
    # 그대로 두면 "라벨 0 · 이미지 0"으로 조용히 끝나 오타를 못 잡는다.
    if not os.path.isdir(root):
        sys.exit(f"--root 폴더가 없습니다: {root}\n"
                 f"  (경로에 공백이 있으면 따옴표로 감싸세요)")
    # 라벨 트리 안에도 이미지가 섞여 있으므로 root 도 색인에 넣는다.
    img_index = build_image_index([root] + list(args.image_root))
    if img_index:
        print(f"이미지 색인 {len(img_index):,}건")

    if not any(True for _ in walk_labels(root)):
        sys.exit(f"--root 아래에 .json 라벨이 없습니다: {root}\n"
                 f"  라벨 zip([T라벨링]…)을 풀었는지, 클래스 폴더(0001.가르마 …)의\n"
                 f"  한 단계 위를 --root로 줬는지 확인하세요.")

    # ── scan 모드 ──────────────────────────────────────────
    if args.scan:
        stat = collections.defaultdict(lambda: [0, 0])  # class → [json, jpg]
        sex_raw = collections.Counter()                 # 원본 sex 값 분포
        for jp in walk_labels(root):
            rel = os.path.relpath(jp, root).replace("\\", "/").split("/")
            cls = rel[0] if len(rel) > 1 else "?"
            stat[cls][0] += 1
            try:
                lab = load_label(jp)
            except Exception:
                continue
            sex_raw[sex_key(lab.get("sex"))] += 1
            if image_for(jp, lab, img_index):
                stat[cls][1] += 1
        print(f"{'클래스':<24}{'라벨':>9}{'이미지':>9}  상태")
        tj = ti = 0
        for cls in sorted(stat):
            j, i = stat[cls]
            tj += j; ti += i
            mark = "OK" if i == j else ("없음" if i == 0 else "일부")
            print(f"{cls:<24}{j:>9}{i:>9}  {mark}")
        print(f"{'합계':<24}{tj:>9}{ti:>9}")

        # sex 값이 SEX_ALIASES에 없으면 전부 unknown으로 빠지므로 여기서 확인한다.
        print("\nsex 라벨 값 분포")
        for val, n in sex_raw.most_common():
            norm = normalize_sex(None if val == "NaN" else val.strip("'\""))
            print(f"  {val:<12}{n:>9}  → {norm}")
        if any(normalize_sex(v.strip('\'"')) == "unknown"
               for v in sex_raw if v != "NaN"):
            print("  ※ unknown이 있으면 SEX_ALIASES에 그 값을 추가하세요.")
        return

    # ── 후보 수집 ──────────────────────────────────────────
    cands = collections.defaultdict(list)   # (sex, style) → [후보]
    n_seen = n_noimg = 0
    n_sex_drop = collections.Counter()      # 성별 때문에 버린 건수
    for jp in walk_labels(root):
        n_seen += 1
        try:
            lab = load_label(jp)
        except Exception:
            continue

        if args.angle != "all":
            if lab.get("front") is not True:
                continue
            hz = lab.get("horizontal")
            try:
                hz = abs(float(hz))
            except (TypeError, ValueError):
                continue
            if args.angle == "front" and hz != 0:
                continue
            if args.angle == "front_slight" and hz > 1:
                continue

        sex = normalize_sex(lab.get("sex"))
        if args.sex != "all" and sex != args.sex:
            n_sex_drop[sex] += 1
            continue

        ip = image_for(jp, lab, img_index)
        if not ip:
            n_noimg += 1
            continue

        style = str(lab.get("basestyle") or "").strip()
        if not style:
            continue

        # 정렬 우선순위: 수직 '중' 우선 → 파일명 (재현성)
        vert_rank = {"중": 0}.get(str(lab.get("vertical")), 1)
        cands[(sex, style)].append((vert_rank, str(lab.get("source")), jp, ip))

    if not cands:
        print("조건에 맞는 이미지가 없습니다. --scan 으로 이미지 압축 해제 상태부터 확인하세요.")
        print(f"  라벨 {n_seen}건 중 이미지 없음 {n_noimg}건")
        if n_sex_drop:
            drop = ", ".join(f"{s} {n}건" for s, n in n_sex_drop.most_common())
            print(f"  성별(--sex {args.sex}) 불일치로 제외: {drop}")
            if n_sex_drop.get("unknown"):
                print("  ※ unknown이 많으면 --scan 으로 sex 값 표기부터 확인하세요.")
        return

    anchors_out = collections.defaultdict(dict)   # sex → {style_id: 앵커}
    rows = collections.defaultdict(list)          # sex → [catalog 행]
    made_dirs = set()
    n_ok = n_skip = 0
    skip_why = collections.Counter()

    for sex, style in sorted(cands):
        slug = SLUG.get(style, style)
        sex_dir = os.path.join(args.out_dir, sex)
        if sex not in made_dirs:
            os.makedirs(sex_dir, exist_ok=True)
            if args.debug_overlay:
                os.makedirs(os.path.join(sex_dir, "_overlay"), exist_ok=True)
            made_dirs.add(sex)

        # 후보를 미리 per_style개만 잘라두면, 그중 하나가 읽기 실패로 떨어질 때
        # 그 자리가 그냥 비어버린다(데이터셋에 확장자만 .JPG인 JSON이 섞여 있다).
        # 성공한 개수를 세면서 필요한 만큼 다음 인물로 계속 넘어간다.
        picks, used_person = [], set()
        for vr, person, jp, ip in sorted(cands[(sex, style)]):
            if person in used_person:      # 인물 중복 방지
                continue
            used_person.add(person)
            picks.append((jp, ip))

        k = 0
        for jp, ip in picks:
            if k >= args.per_style:
                break
            # 실패한 시도는 번호를 소비하지 않는다. 성공했을 때만 k를 올린다.
            style_id_seed = f"khair_{SEX_SLUG[sex]}_{slug}_{k + 1:02d}"
            lab = load_label(jp)
            hair = parse_polys(lab.get("polygon1"))
            face = parse_polys(lab.get("polygon2"))
            if not hair or not face:
                n_skip += 1
                skip_why["폴리곤 없음"] += 1
                continue

            img = imread_u(ip)
            if img is None:
                n_skip += 1
                skip_why["이미지 읽기 실패"] += 1
                continue

            anc = compute_anchors(face, args.top_lift, args.temple_widen)
            if anc is None:
                n_skip += 1
                skip_why["앵커 계산 실패"] += 1
                continue

            area = sum(cv2.contourArea(r) for r in hair)
            if area < img.shape[0] * img.shape[1] * args.min_hair_ratio:
                n_skip += 1
                skip_why["머리 면적 미달"] += 1
                continue

            made = make_cutout(img, hair, anc, face_polys=face,
                               face_mode=args.face_mode, feather=args.feather,
                               fade_ratio=args.fade_ratio,
                               fade_gamma=args.fade_gamma,
                               fade_noise=args.fade_noise,
                               # 노이즈는 스타일마다 다르되 재실행 시 같아야 한다
                               seed=zlib.crc32(style_id_seed.encode("utf-8")))
            if made is None:
                n_skip += 1
                skip_why["컷아웃 생성 실패"] += 1
                continue
            rgba, moved, box = made

            k += 1
            style_id = style_id_seed
            png = os.path.join(sex_dir, style_id + ".png")
            imwrite_u(png, rgba)
            anchors_out[sex][style_id] = moved

            rows[sex].append({
                "style_id": style_id, "basestyle": style, "slug": slug,
                "png": os.path.basename(png), "source": lab.get("source"),
                "src_image": os.path.relpath(ip, root),
                "sex_norm": sex,
                "sex": lab.get("sex"), "length": lab.get("length"),
                "curl": lab.get("curl"), "bang": lab.get("bang"),
                "side": lab.get("side"), "color": lab.get("color"),
                "vertical": lab.get("vertical"), "horizontal": lab.get("horizontal"),
                "crop_w": rgba.shape[1], "crop_h": rgba.shape[0],
            })
            n_ok += 1

            if args.debug_overlay:
                ov = img.copy()
                for r in hair:
                    cv2.polylines(ov, [np.round(r).astype(np.int32)], True, (0, 255, 0), 2)
                for r in face:
                    cv2.polylines(ov, [np.round(r).astype(np.int32)], True, (0, 0, 255), 2)
                for name, c in (("top_center", (255, 255, 0)),
                                ("left_temple", (255, 0, 255)),
                                ("right_temple", (255, 0, 255))):
                    p = anc[name]
                    cv2.circle(ov, (int(p[0]), int(p[1])), 9, c, -1)
                cv2.rectangle(ov, (box[0], box[1]), (box[2], box[3]), (255, 255, 255), 2)
                imwrite_u(os.path.join(sex_dir, "_overlay", style_id + ".jpg"), ov)

    # ── 성별별로 anchors.json / catalog.csv 한 벌씩 ────────
    for sex in sorted(made_dirs):
        sex_dir = os.path.join(args.out_dir, sex)
        with open(os.path.join(sex_dir, "anchors.json"), "w", encoding="utf-8") as f:
            json.dump(anchors_out[sex], f, ensure_ascii=False, indent=2)
        if rows[sex]:
            with open(os.path.join(sex_dir, "catalog.csv"), "w",
                      newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[sex][0].keys()))
                w.writeheader()
                w.writerows(rows[sex])

    print(f"생성 {n_ok}개 · 건너뜀 {n_skip}개 · (성별,스타일) {len(cands)}종")
    if skip_why:
        print("  건너뛴 이유: " + ", ".join(f"{k} {v}" for k, v in skip_why.most_common()))
    print(f"  라벨 {n_seen}건 중 이미지 없음 {n_noimg}건")
    if n_sex_drop:
        drop = ", ".join(f"{s} {n}건" for s, n in n_sex_drop.most_common())
        print(f"  성별(--sex {args.sex}) 불일치로 제외: {drop}")
    for sex in sorted(made_dirs):
        styles = sum(1 for s, _ in cands if s == sex)
        print(f"  → {os.path.join(args.out_dir, sex)}/  "
              f"{len(rows[sex])}개 / {styles}스타일  (PNG, anchors.json, catalog.csv)")


if __name__ == "__main__":
    main()
