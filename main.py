"""
얼굴형 맞춤 헤어 매치 파이프라인 CLI.

사용 예:
    python main.py --image input/photo.jpg --output result.png
    python main.py --image input/photo.jpg --style bob --output result.png
    python main.py --image input/photo.jpg --style khair_f_hush_03
    python main.py --list-styles
    python main.py --image input/photo.jpg --assets-dir assets/khair/male
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

from imgio import imread_u, imwrite_u
from landmarks import FaceMeshDetector
from face_shape import classify_face_shape, FACE_SHAPE_KOREAN
from hair_mask import create_segmenter, estimate_hair_mask, SelfieSegmenter
from hair_compositor import composite_hairstyle
from hairstyles import STYLE_INFO, recommend

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ASSET_DIR = os.path.join(HERE, "assets", "khair", "female")


def enable_utf8_console():
    """콘솔 코드페이지와 파이썬 출력 인코딩을 모두 UTF-8로 맞춰 한글 깨짐을 막는다.

    윈도우 콘솔 기본값은 cp949라 양쪽이 어긋나면 한글이 깨져서 출력된다.
    """
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
        except Exception:
            pass
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass


class StyleLibrary:
    """헤어스타일 에셋 폴더 하나를 읽어 '슬러그 → 사진들'로 묶어둔다.

    extract_hair_assets.py 가 만든 레이아웃을 기준으로 합니다.
        <dir>/anchors.json      style_id → 앵커 3점
        <dir>/catalog.csv       style_id → basestyle/slug 등 메타 (없어도 동작)
        <dir>/<style_id>.png    RGBA 컷아웃

    catalog.csv 가 없으면 style_id 자체를 슬러그로 취급하므로,
    generate_assets.py 가 만든 예전 레이아웃(assets/hairstyles + 상위 anchors.json)도
    그대로 읽힙니다.
    """

    def __init__(self, asset_dir: str):
        self.dir = asset_dir
        if not os.path.isdir(asset_dir):
            raise FileNotFoundError(
                f"에셋 폴더가 없습니다: {asset_dir}\n"
                f"  K-hairstyle 에셋을 먼저 추출하세요:\n"
                f"    python extract_hair_assets.py --root <hqset 경로> --out-dir assets/khair"
            )

        anchor_path = os.path.join(asset_dir, "anchors.json")
        if not os.path.exists(anchor_path):
            # 예전 레이아웃: PNG는 assets/hairstyles/, 앵커는 그 상위 assets/anchors.json
            anchor_path = os.path.join(os.path.dirname(asset_dir), "anchors.json")
        if not os.path.exists(anchor_path):
            raise FileNotFoundError(f"anchors.json 을 찾지 못했습니다: {asset_dir}")

        with open(anchor_path, "r", encoding="utf-8") as f:
            self.anchors = json.load(f)
        if not self.anchors:
            raise RuntimeError(f"등록된 스타일이 없습니다: {anchor_path}")

        # style_id → slug (catalog.csv가 있으면 그쪽을 따른다)
        self.slug_of = {sid: sid for sid in self.anchors}
        catalog = os.path.join(asset_dir, "catalog.csv")
        if os.path.exists(catalog):
            with open(catalog, "r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    sid = row.get("style_id")
                    if sid in self.anchors and row.get("slug"):
                        self.slug_of[sid] = row["slug"]

        self.by_slug = {}
        for sid in sorted(self.anchors):
            self.by_slug.setdefault(self.slug_of[sid], []).append(sid)

    def resolve(self, name: str) -> str | None:
        """슬러그(bob) 또는 개별 사진 id(khair_f_bob_01) 를 style_id로 바꾼다."""
        if name in self.anchors:
            return name
        ids = self.by_slug.get(name)
        return ids[0] if ids else None

    def load(self, style_id: str):
        path = os.path.join(self.dir, style_id + ".png")
        rgba = imread_u(path, -1)  # -1 = IMREAD_UNCHANGED
        if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
            raise RuntimeError(f"{path} 를 RGBA로 읽지 못했습니다.")
        a = self.anchors[style_id]
        anchors = np.array(
            [a["top_center"], a["left_temple"], a["right_temple"]], dtype=np.float32
        )
        return rgba, anchors

    def label(self, slug: str) -> str:
        return STYLE_INFO.get(slug, {}).get("label", slug)


def sex_of_assets(asset_dir: str) -> str:
    """에셋 폴더 이름(.../female, .../male)에서 추천 테이블 축을 고른다."""
    base = os.path.basename(os.path.normpath(asset_dir))
    return base if base in ("female", "male") else "female"


def run(image_path: str, output_path: str, style_name: str | None, asset_dir: str):
    lib = StyleLibrary(asset_dir)

    image = imread_u(image_path)
    if image is None:
        print(f"이미지를 읽을 수 없습니다: {image_path}")
        sys.exit(1)

    detector = FaceMeshDetector()
    face = detector.detect(image)
    if face is None:
        print("얼굴을 찾지 못했습니다. 정면 얼굴 사진을 사용하세요.")
        detector.close()
        sys.exit(1)

    shape, metrics, scores = classify_face_shape(face)
    print(f"[얼굴형 분류] {FACE_SHAPE_KOREAN[shape]} ({shape})")
    print(
        f"  length/width={metrics.length_to_width:.2f}  "
        f"jaw/cheek={metrics.jaw_to_cheek:.2f}  forehead/cheek={metrics.forehead_to_cheek:.2f}"
    )
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    print("  확률:", "  ".join(f"{FACE_SHAPE_KOREAN[k]} {v*100:.0f}%" for k, v in ranked))

    sex = sex_of_assets(asset_dir)
    wanted = recommend(shape, sex)
    available = [s for s in wanted if s in lib.by_slug]
    print(f"[추천 헤어스타일] {shape} 얼굴형 추천 순위:")
    for i, slug in enumerate(wanted, 1):
        info = STYLE_INFO.get(slug, {})
        mark = "" if slug in lib.by_slug else "  (에셋 없음)"
        print(f"  {i}. {info.get('label', slug)} - {info.get('reason', '')}{mark}")

    if style_name:
        chosen = lib.resolve(style_name)
        if chosen is None:
            print(f"알 수 없는 스타일: {style_name}. --list-styles로 확인하세요.")
            detector.close()
            sys.exit(1)
    elif available:
        chosen = lib.resolve(available[0])
    else:
        # 추천 목록의 스타일을 하나도 안 갖고 있으면 보유분 중 아무거나로 진행한다.
        chosen = sorted(lib.anchors)[0]
        print("  ※ 추천 스타일의 에셋이 없어 보유한 스타일로 대체합니다.")

    print(f"[합성 진행] 선택된 스타일: {chosen} ({lib.label(lib.slug_of[chosen])})")

    segmenter = create_segmenter()
    hair_mask = estimate_hair_mask(image, face, segmenter)

    # 인물 실루엣: 기존 머리 자리를 지울 때 '배경'과 '몸 위'를 갈라 쓰기 위함.
    person = SelfieSegmenter()
    person_mask = person.person_mask(image)
    person.close()

    style_rgba, style_anchors = lib.load(chosen)
    result, _ = composite_hairstyle(image, face, hair_mask, style_rgba, style_anchors,
                                    person_mask)

    side_by_side = np.hstack([image, result])
    imwrite_u(output_path, result)
    base, ext = os.path.splitext(output_path)
    imwrite_u(f"{base}_before_after{ext}", side_by_side)

    detector.close()
    segmenter.close()
    print(f"[완료] 결과 저장: {output_path}")
    print(f"[완료] 비교 이미지 저장: {base}_before_after{ext}")


def list_styles(asset_dir: str):
    lib = StyleLibrary(asset_dir)
    print(f"에셋 폴더: {lib.dir}")
    for slug in sorted(lib.by_slug):
        info = STYLE_INFO.get(slug, {})
        ids = lib.by_slug[slug]
        print(f"- {slug} ({info.get('label', slug)}) · 사진 {len(ids)}장: {', '.join(ids)}")
        if info.get("reason"):
            print(f"    {info['reason']}")


if __name__ == "__main__":
    enable_utf8_console()

    parser = argparse.ArgumentParser(description="얼굴형 맞춤 헤어 매치 파이프라인")
    parser.add_argument("--image", type=str, help="입력 얼굴 사진 경로")
    parser.add_argument("--output", type=str, default="result.png", help="결과 저장 경로")
    parser.add_argument("--style", type=str, default=None,
                        help="강제로 지정할 스타일. 슬러그(bob) 또는 사진 id(khair_f_bob_01)")
    parser.add_argument("--assets-dir", type=str, default=DEFAULT_ASSET_DIR,
                        help="헤어스타일 에셋 폴더 (기본: assets/khair/female)")
    parser.add_argument("--list-styles", action="store_true", help="사용 가능한 스타일 목록 출력")
    args = parser.parse_args()

    if args.list_styles:
        list_styles(args.assets_dir)
        sys.exit(0)

    if not args.image:
        parser.error("--image 인자가 필요합니다 (또는 --list-styles 사용)")

    run(args.image, args.output, args.style, args.assets_dir)
