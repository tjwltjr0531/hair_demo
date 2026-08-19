# -*- coding: utf-8 -*-
"""LaMa(ONNX) 기반 인페인팅.

cv2.inpaint(TELEA)는 경계에서 색을 밀어 넣는 방식이라 넓은 면적을 메우면
뭉갠 자국이 남습니다. 원본 머리보다 짧은 스타일을 합성할 때 이미지의 40%를
새로 지어내야 하는 경우가 생겨서, 그 구간이 품질을 좌우합니다.
LaMa는 넓은 마스크를 채우도록 학습된 모델이라 이 경우를 정면으로 겨냥합니다.

모델 다운로드 (한 번만, 약 200MB):
    https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx
    → models/lama_fp32.onnx 로 저장
"""
import os

import cv2
import numpy as np

DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "lama_fp32.onnx")
MODEL_URL = "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx"

# 이 export는 512x512 고정 입력이다.
SIDE = 512


class LamaInpainter:
    """image(BGR) + mask(0/255) → 메워진 BGR 이미지."""

    def __init__(self, model_path: str = DEFAULT_MODEL_PATH):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"모델 파일이 없습니다: {model_path}\n다음에서 받아 저장하세요:\n  {MODEL_URL}"
            )
        import onnxruntime as ort

        self.path = model_path
        self._sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])

    def _run(self, crop_bgr, crop_mask):
        rgb = cv2.cvtColor(cv2.resize(crop_bgr, (SIDE, SIDE), interpolation=cv2.INTER_AREA),
                           cv2.COLOR_BGR2RGB)
        m = cv2.resize(crop_mask, (SIDE, SIDE), interpolation=cv2.INTER_NEAREST)
        x = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        mm = (m > 127).astype(np.float32)[None, None]
        out = self._sess.run(None, {"image": x, "mask": mm})[0][0]
        out = np.clip(out.transpose(1, 2, 0), 0, 255).astype(np.uint8)
        return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

    def __call__(self, image_bgr, mask, pad_ratio: float = 0.25):
        """마스크 주변만 잘라 512로 넣는다.

        이미지 전체를 512로 줄여 넣으면 메울 자리의 실효 해상도가 크게 떨어진다.
        마스크 바깥은 어차피 원본을 그대로 쓰므로, 필요한 구역만 크게 보내는 편이 낫다.
        """
        mask_bin = (mask > 30).astype(np.uint8) * 255
        if mask_bin.sum() == 0:
            return image_bgr.copy()

        h, w = image_bgr.shape[:2]
        ys, xs = np.where(mask_bin > 0)
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1

        # 주변 맥락을 조금 포함시키고, 정사각형으로 맞춰 종횡비 왜곡을 막는다.
        pad = int(max(x1 - x0, y1 - y0) * pad_ratio)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        side = min(max(x1 - x0, y1 - y0) + 2 * pad, min(h, w))
        x0 = max(0, min(cx - side // 2, w - side))
        y0 = max(0, min(cy - side // 2, h - side))
        x1, y1 = x0 + side, y0 + side

        crop = image_bgr[y0:y1, x0:x1]
        cmask = mask_bin[y0:y1, x0:x1]
        filled = cv2.resize(self._run(crop, cmask), (crop.shape[1], crop.shape[0]),
                            interpolation=cv2.INTER_LINEAR)

        # 마스크 안쪽만 교체. 경계는 부드럽게 이어 붙인다.
        a = (cv2.GaussianBlur(cmask, (9, 9), 0).astype(np.float32) / 255.0)[..., None]
        out = image_bgr.copy()
        out[y0:y1, x0:x1] = (filled * a + crop * (1 - a)).astype(np.uint8)
        return out


def create_inpainter(model_path: str = DEFAULT_MODEL_PATH, verbose: bool = True):
    """모델이 있으면 LamaInpainter, 없으면 None(→ cv2.inpaint 폴백)."""
    try:
        inp = LamaInpainter(model_path)
        if verbose:
            print(f"[인페인트] LaMa 사용: {model_path}")
        return inp
    except FileNotFoundError:
        if verbose:
            print("[인페인트] LaMa 모델이 없어 cv2.inpaint로 동작합니다.")
            print(f"           품질을 높이려면 받아두세요: {MODEL_URL}")
        return None
    except ImportError:
        if verbose:
            print("[인페인트] onnxruntime 이 없어 cv2.inpaint로 동작합니다.  pip install onnxruntime")
        return None
