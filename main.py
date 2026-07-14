"""
얼굴형 맞춤 헤어 매치 파이프라인 CLI.

사용 예:
    python main.py --image input/photo.jpg --output result.png
    python main.py --image input/photo.jpg --style short_bob --output result.png
    python main.py --list-styles
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

from landmarks import FaceMeshDetector
from face_shape import classify_face_shape, FACE_SHAPE_KOREAN
from hair_mask import SelfieSegmenter, estimate_hair_mask
from hair_compositor import composite_hairstyle
from hairstyles import STYLE_INFO, recommend

ASSET_DIR = os.path.join(os.path.dirname(__file__), "assets", "hairstyles")
ANCHOR_PATH = os.path.join(os.path.dirname(__file__), "assets", "anchors.json")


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


def load_style(name: str):
    with open(ANCHOR_PATH, "r", encoding="utf-8") as f:
        anchors = json.load(f)
    if name not in anchors:
        raise ValueError(f"알 수 없는 스타일: {name}. --list-styles로 확인하세요.")
    path = os.path.join(ASSET_DIR, f"{name}.png")
    rgba = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if rgba is None or rgba.shape[2] != 4:
        raise RuntimeError(f"{path} 를 RGBA로 읽지 못했습니다. generate_assets.py를 먼저 실행하세요.")
    a = anchors[name]
    style_anchors = np.array(
        [a["top_center"], a["left_temple"], a["right_temple"]], dtype=np.float32
    )
    return rgba, style_anchors


def run(image_path: str, output_path: str, style_name: str | None):
    if not os.path.exists(ASSET_DIR) or not os.listdir(ASSET_DIR):
        print("헤어스타일 에셋이 없습니다. 먼저 다음을 실행하세요: python generate_assets.py")
        sys.exit(1)

    image = cv2.imread(image_path)
    if image is None:
        print(f"이미지를 읽을 수 없습니다: {image_path}")
        sys.exit(1)

    detector = FaceMeshDetector()
    face = detector.detect(image)
    if face is None:
        print("얼굴을 찾지 못했습니다. 정면 얼굴 사진을 사용하세요.")
        sys.exit(1)

    shape, metrics, scores = classify_face_shape(face)
    print(f"[얼굴형 분류] {FACE_SHAPE_KOREAN[shape]} ({shape})")
    print(
        f"  length/width={metrics.length_to_width:.2f}  "
        f"jaw/cheek={metrics.jaw_to_cheek:.2f}  forehead/cheek={metrics.forehead_to_cheek:.2f}"
    )
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    print("  확률:", "  ".join(f"{FACE_SHAPE_KOREAN[k]} {v*100:.0f}%" for k, v in ranked))

    recommended = recommend(shape)
    print(f"[추천 헤어스타일] {shape} 얼굴형 추천 순위:")
    for i, s in enumerate(recommended, 1):
        info = STYLE_INFO.get(s, {})
        print(f"  {i}. {info.get('label', s)} - {info.get('reason', '')}")

    chosen = style_name or recommended[0]
    print(f"[합성 진행] 선택된 스타일: {chosen}")

    segmenter = SelfieSegmenter()
    hair_mask = estimate_hair_mask(image, face, segmenter)
    style_rgba, style_anchors = load_style(chosen)
    result, _ = composite_hairstyle(image, face, hair_mask, style_rgba, style_anchors)

    side_by_side = np.hstack([image, result])
    cv2.imwrite(output_path, result)
    base, ext = os.path.splitext(output_path)
    cv2.imwrite(f"{base}_before_after{ext}", side_by_side)

    detector.close()
    segmenter.close()
    print(f"[완료] 결과 저장: {output_path}")
    print(f"[완료] 비교 이미지 저장: {base}_before_after{ext}")


def list_styles():
    with open(ANCHOR_PATH, "r", encoding="utf-8") as f:
        anchors = json.load(f)
    for name in anchors:
        info = STYLE_INFO.get(name, {})
        print(f"- {name}: {info.get('label', name)} ({info.get('reason', '')})")


if __name__ == "__main__":
    enable_utf8_console()

    parser = argparse.ArgumentParser(description="얼굴형 맞춤 헤어 매치 파이프라인")
    parser.add_argument("--image", type=str, help="입력 얼굴 사진 경로")
    parser.add_argument("--output", type=str, default="result.png", help="결과 저장 경로")
    parser.add_argument("--style", type=str, default=None, help="강제로 지정할 헤어스타일 이름")
    parser.add_argument("--list-styles", action="store_true", help="사용 가능한 스타일 목록 출력")
    args = parser.parse_args()

    if args.list_styles:
        list_styles()
        sys.exit(0)

    if not args.image:
        parser.error("--image 인자가 필요합니다 (또는 --list-styles 사용)")

    run(args.image, args.output, args.style)
