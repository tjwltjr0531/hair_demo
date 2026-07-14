"""
데모용 헤어스타일 PNG(RGBA) + 앵커 좌표를 절차적으로 생성하는 스크립트.

실제 서비스라면 이 파일 대신, 실제로 촬영/세그멘테이션된 헤어스타일 사진을
투명 배경 PNG로 준비하고, 각 이미지의 정수리/좌우 관자놀이 픽셀 좌표를
anchors.json에 수기로(혹은 자동 검출로) 기록해야 합니다. 여기서는 네트워크로
실제 사진 에셋을 받아올 수 없는 샌드박스 환경이라 대신 간단한 실루엣을 그려
파이프라인 전체가 동작하는 것을 보여주는 용도로만 사용합니다.

설계 원칙: 외곽 실루엣은 항상 '단순한 볼록 다각형'(안쪽으로 파고드는 홈/노치
없음)으로만 그린다. 얼굴이 보이는 구멍은 별도의 _cut_face_hole 함수가 전담해서
뚫는다. 이렇게 역할을 분리하면 외곽 폴리곤이 자기교차하거나, 3점 affine
워핑으로 비율이 눌렸을 때 특정 부위(특히 눈/코 높이)에 원본 실루엣 조각이
남아 비쳐 보이는 문제를 원천적으로 방지할 수 있다.

캔버스 크기: 600x600. 각 스타일마다 top_center / left_temple / right_temple
3개의 앵커를 이 캔버스 좌표계 기준으로 함께 저장한다.
"""
import json
import os

import cv2
import numpy as np

CANVAS = 600
OUT_DIR = os.path.join(os.path.dirname(__file__), "assets", "hairstyles")
ANCHOR_PATH = os.path.join(os.path.dirname(__file__), "assets", "anchors.json")

HAIR_COLOR = (30, 24, 20)  # BGR, 짙은 브라운/블랙

TOP_CENTER = (300, 90)
LEFT_TEMPLE = (185, 190)
RIGHT_TEMPLE = (415, 190)


def _blank_rgba():
    return np.zeros((CANVAS, CANVAS, 4), dtype=np.uint8)


def _fill_with_feather(canvas, poly_points, feather=16):
    alpha = np.zeros((CANVAS, CANVAS), dtype=np.uint8)
    cv2.fillPoly(alpha, [poly_points.astype(np.int32)], 255)
    alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=feather)
    alpha = np.clip(alpha.astype(np.float32) * 1.4, 0, 255).astype(np.uint8)
    canvas[:, :, 0] = HAIR_COLOR[0]
    canvas[:, :, 1] = HAIR_COLOR[1]
    canvas[:, :, 2] = HAIR_COLOR[2]
    canvas[:, :, 3] = alpha
    return canvas


def _cut_face_hole(canvas, top_center, left_temple, right_temple, feather=20):
    temple_dist = abs(right_temple[0] - left_temple[0])
    hole_w = temple_dist * 1.05
    hole_h = temple_dist * 1.6
    center_x = (left_temple[0] + right_temple[0]) / 2.0
    hole_top = top_center[1] + (left_temple[1] - top_center[1]) * -0.05
    hole_bottom = hole_top + hole_h
    half_w = hole_w / 2.0
    corner_r = hole_w * 0.08

    left = center_x - half_w
    right = center_x + half_w

    hole = np.zeros(canvas.shape[:2], dtype=np.uint8)
    cv2.rectangle(
        hole, (int(left), int(hole_top + corner_r)), (int(right), int(hole_bottom - corner_r)),
        255, -1,
    )
    cv2.rectangle(
        hole, (int(left + corner_r), int(hole_top)), (int(right - corner_r), int(hole_bottom)),
        255, -1,
    )
    for cx, cy in [
        (left + corner_r, hole_top + corner_r),
        (right - corner_r, hole_top + corner_r),
        (left + corner_r, hole_bottom - corner_r),
        (right - corner_r, hole_bottom - corner_r),
    ]:
        cv2.circle(hole, (int(cx), int(cy)), int(corner_r), 255, -1)

    if feather > 0:
        hole = cv2.GaussianBlur(hole, (0, 0), sigmaX=feather)

    alpha = canvas[:, :, 3].astype(np.float32)
    hole_f = hole.astype(np.float32) / 255.0
    canvas[:, :, 3] = np.clip(alpha * (1.0 - hole_f), 0, 255).astype(np.uint8)
    return canvas


def _add_strand_texture(canvas, n=40, seed=0):
    rng = np.random.RandomState(seed)
    ys, xs = np.where(canvas[:, :, 3] > 40)
    if len(xs) == 0:
        return canvas
    for _ in range(n):
        i = rng.randint(0, len(xs))
        x0, y0 = int(xs[i]), int(ys[i])
        length = rng.randint(20, 60)
        angle = rng.uniform(-0.3, 0.3) + np.pi / 2
        x1 = int(x0 + length * np.cos(angle))
        y1 = int(y0 + length * np.sin(angle))
        shade = rng.randint(-10, 25)
        color = tuple(int(np.clip(c + shade, 0, 255)) for c in HAIR_COLOR)
        cv2.line(canvas, (x0, y0), (x1, y1), color + (int(canvas[y0, x0, 3]),), 1,
                 lineType=cv2.LINE_AA)
    return canvas


def _simple_outer_silhouette(bottom_y, bottom_half_w, shoulder_half_w=125, shoulder_y=160,
                              crown_y=55):
    cx = TOP_CENTER[0]
    poly = np.array([
        (cx, crown_y),
        (cx - shoulder_half_w, shoulder_y),
        (cx - bottom_half_w, bottom_y),
        (cx + bottom_half_w, bottom_y),
        (cx + shoulder_half_w, shoulder_y),
    ])
    return poly


def style_long_layered():
    poly = _simple_outer_silhouette(bottom_y=560, bottom_half_w=170, shoulder_half_w=135)
    canvas = _fill_with_feather(_blank_rgba(), poly, feather=16)
    canvas = _add_strand_texture(canvas, n=60, seed=1)
    return canvas, TOP_CENTER, LEFT_TEMPLE, RIGHT_TEMPLE


def style_short_bob():
    poly = _simple_outer_silhouette(bottom_y=430, bottom_half_w=145, shoulder_half_w=125)
    canvas = _fill_with_feather(_blank_rgba(), poly, feather=14)
    canvas = _add_strand_texture(canvas, n=45, seed=2)
    return canvas, TOP_CENTER, LEFT_TEMPLE, RIGHT_TEMPLE


def style_pixie_short():
    poly = _simple_outer_silhouette(bottom_y=250, bottom_half_w=120, shoulder_half_w=118,
                                     shoulder_y=140, crown_y=45)
    canvas = _fill_with_feather(_blank_rgba(), poly, feather=12)
    canvas = _add_strand_texture(canvas, n=30, seed=3)
    return canvas, TOP_CENTER, LEFT_TEMPLE, RIGHT_TEMPLE


def style_side_swept_bangs_medium():
    poly = _simple_outer_silhouette(bottom_y=420, bottom_half_w=150, shoulder_half_w=130)
    canvas = _fill_with_feather(_blank_rgba(), poly, feather=15)
    canvas = _add_strand_texture(canvas, n=55, seed=4)
    return canvas, TOP_CENTER, LEFT_TEMPLE, RIGHT_TEMPLE


def style_curtain_bangs_long():
    poly = _simple_outer_silhouette(bottom_y=560, bottom_half_w=165, shoulder_half_w=133)
    canvas = _fill_with_feather(_blank_rgba(), poly, feather=16)
    canvas = _add_strand_texture(canvas, n=60, seed=5)
    return canvas, TOP_CENTER, LEFT_TEMPLE, RIGHT_TEMPLE


def style_long_straight():
    poly = _simple_outer_silhouette(bottom_y=570, bottom_half_w=160, shoulder_half_w=132)
    canvas = _fill_with_feather(_blank_rgba(), poly, feather=16)
    canvas = _add_strand_texture(canvas, n=55, seed=6)
    return canvas, TOP_CENTER, LEFT_TEMPLE, RIGHT_TEMPLE


STYLE_BUILDERS = {
    "long_layered": style_long_layered,
    "short_bob": style_short_bob,
    "pixie_short": style_pixie_short,
    "side_swept_bangs_medium": style_side_swept_bangs_medium,
    "curtain_bangs_long": style_curtain_bangs_long,
    "long_straight": style_long_straight,
}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    anchors = {}
    for name, builder in STYLE_BUILDERS.items():
        canvas, top_c, left_t, right_t = builder()
        canvas = _cut_face_hole(canvas, top_c, left_t, right_t)
        path = os.path.join(OUT_DIR, f"{name}.png")
        cv2.imwrite(path, canvas)
        anchors[name] = {
            "top_center": list(top_c),
            "left_temple": list(left_t),
            "right_temple": list(right_t),
        }
        print(f"generated {path}")
    with open(ANCHOR_PATH, "w", encoding="utf-8") as f:
        json.dump(anchors, f, ensure_ascii=False, indent=2)
    print(f"anchors saved to {ANCHOR_PATH}")


if __name__ == "__main__":
    main()
