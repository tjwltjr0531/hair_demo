# -*- coding: utf-8 -*-
"""확산 인페인팅으로 헤어를 바꾼다 (GPU 환경용).

  python run_diffusion.py --image input/photo.jpg --style bob
  python run_diffusion.py --image input/photo.jpg --style bob --no-ip-adapter
  python run_diffusion.py --image input/photo.jpg --style bob --mask-only   # GPU 없이 마스크만 확인

--mask-only 는 torch 없이도 동작하므로, 생성 전에 마스크가 맞는지
CPU 환경에서 먼저 검증할 때 씁니다.
"""
import argparse
import os
import sys

import cv2
import numpy as np

from imgio import imread_u, imwrite_u
from landmarks import FaceMeshDetector
from face_shape import classify_face_shape, FACE_SHAPE_KOREAN
from hair_mask import create_segmenter, estimate_hair_mask
from hair_compositor import warp_hairstyle
from hair_diffusion import build_edit_mask, reference_image
from hairstyles import STYLE_INFO, NEGATIVE_PROMPT, prompt_for, recommend
from main import StyleLibrary, DEFAULT_ASSET_DIR, enable_utf8_console, sex_of_assets


def main():
    ap = argparse.ArgumentParser(description="확산 인페인팅 헤어 합성")
    ap.add_argument("--image", required=True)
    ap.add_argument("--output", default="result_diffusion.png")
    ap.add_argument("--style", default=None, help="슬러그(bob) 또는 사진 id")
    ap.add_argument("--assets-dir", default=DEFAULT_ASSET_DIR)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--ip-scale", type=float, default=0.6,
                    help="참조 이미지를 얼마나 따를지. 높이면 스타일 재현↑ 자연스러움↓")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--side", type=int, default=512)
    ap.add_argument("--halo", type=float, default=0.22,
                    help="머리 주변으로 다시 그릴 여유. 긴 스타일일수록 크게")
    ap.add_argument("--no-ip-adapter", action="store_true",
                    help="참조 이미지 없이 프롬프트만으로 생성")
    ap.add_argument("--mask-only", action="store_true",
                    help="생성 없이 마스크 오버레이만 저장 (GPU 불필요)")
    args = ap.parse_args()

    image = imread_u(args.image)
    if image is None:
        sys.exit(f"이미지를 읽을 수 없습니다: {args.image}")

    lib = StyleLibrary(args.assets_dir)
    detector = FaceMeshDetector()
    face = detector.detect(image)
    if face is None:
        detector.close()
        sys.exit("얼굴을 찾지 못했습니다. 정면 얼굴 사진을 사용하세요.")

    shape, _metrics, _scores = classify_face_shape(face)
    sex = sex_of_assets(args.assets_dir)
    print(f"[얼굴형] {FACE_SHAPE_KOREAN[shape]} ({shape})")

    name = args.style
    if name is None:
        avail = [s for s in recommend(shape, sex) if s in lib.by_slug]
        name = avail[0] if avail else sorted(lib.by_slug)[0]
    style_id = lib.resolve(name)
    if style_id is None:
        detector.close()
        sys.exit(f"알 수 없는 스타일: {name}")
    slug = lib.slug_of[style_id]
    print(f"[스타일] {style_id} ({STYLE_INFO.get(slug, {}).get('label', slug)})")

    segmenter = create_segmenter()
    hair_mask = estimate_hair_mask(image, face, segmenter)
    segmenter.close()

    style_rgba, style_anchors = lib.load(style_id)
    warped = warp_hairstyle(style_rgba, style_anchors, face)
    edit_mask = build_edit_mask(face, hair_mask, warped[:, :, 3], halo=args.halo)
    detector.close()

    print(f"[마스크] 다시 그릴 영역 {100 * (edit_mask > 127).mean():.1f}%")

    if args.mask_only:
        ov = image.copy()
        red = np.zeros_like(ov); red[:, :, 2] = 255
        a = (edit_mask.astype(np.float32) / 255.0 * 0.45)[..., None]
        ov = (red * a + ov * (1 - a)).astype(np.uint8)
        base, ext = os.path.splitext(args.output)
        imwrite_u(f"{base}_mask{ext}", np.hstack([image, ov]))
        print(f"[완료] 마스크 오버레이: {base}_mask{ext}")
        return

    from hair_diffusion import create_stylist

    stylist = create_stylist(ip_adapter=not args.no_ip_adapter)
    if stylist is None:
        sys.exit("확산 파이프라인을 만들지 못했습니다. GPU 환경에서 실행하세요.")

    prompt = prompt_for(slug)
    print(f"[프롬프트] {prompt}")
    result = stylist(
        image, edit_mask, prompt, NEGATIVE_PROMPT,
        reference_bgr=None if args.no_ip_adapter else reference_image(style_rgba),
        ip_scale=args.ip_scale, steps=args.steps, guidance=args.guidance,
        seed=args.seed, side=args.side,
    )

    imwrite_u(args.output, result)
    base, ext = os.path.splitext(args.output)
    imwrite_u(f"{base}_before_after{ext}", np.hstack([image, result]))
    print(f"[완료] {args.output}")
    print(f"[완료] {base}_before_after{ext}")


if __name__ == "__main__":
    enable_utf8_console()
    main()
