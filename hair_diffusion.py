# -*- coding: utf-8 -*-
"""Stable Diffusion 인페인팅 + IP-Adapter 기반 헤어 합성 (GPU 필요).

기존 어파인 합성(hair_compositor.py)의 한계를 대체하기 위한 경로입니다.
어파인 방식은 남의 머리 픽셀을 그대로 늘려 붙이므로
  · 원본의 조명/모발 질감이 따라오고
  · 고개 각도나 얼굴 비율이 다르면 늘어나며
  · 가려졌던 배경을 지어내야 합니다.
확산 인페인팅은 마스크 안을 한 장면 안에서 새로 그리므로 이 셋이 동시에 풀립니다.

역할 분담
  · 마스크        : 이 파일의 build_edit_mask (CPU만 필요, 단독 검증 가능)
  · 스타일 지시   : hairstyles.prompt_for(slug) + K-hairstyle 컷아웃(IP-Adapter 참조)
  · 생성          : DiffusionHairStylist (torch/diffusers 필요)

이 기계(내장그래픽)에서는 사실상 못 돌립니다. GPU 환경에서 실행하세요.
  pip install -r requirements-gpu.txt
  python run_diffusion.py --image input/photo.jpg --style bob
"""
import os

import cv2
import numpy as np

from landmarks import FaceLandmarks

# SD 1.5 계열 기본값. 512 정사각형이 가장 안정적이다.
DEFAULT_BASE_MODEL = "runwayml/stable-diffusion-inpainting"
DEFAULT_IP_ADAPTER_REPO = "h94/IP-Adapter"
DEFAULT_IP_ADAPTER_WEIGHT = "ip-adapter_sd15.bin"


# ─────────────────────────────────────────────────────────────
# 마스크 (GPU 없이 검증 가능한 부분)
# ─────────────────────────────────────────────────────────────
def build_edit_mask(face: FaceLandmarks, hair_mask: np.ndarray,
                    style_alpha: np.ndarray = None,
                    halo: float = 0.22, face_keep: float = 0.06) -> np.ndarray:
    """확산 모델이 다시 그릴 영역(255)을 만든다.

    두 가지를 동시에 만족해야 한다.
      · 기존 머리를 지울 수 있을 만큼 넓을 것
      · 새 스타일이 원래보다 커질 수 있으니 머리 주변으로 여유가 있을 것
      · 얼굴은 건드리지 말 것 (인물 동일성이 깨지면 헤어 시뮬레이션이 무의미)

    halo 는 얼굴 길이 대비 확장 비율, face_keep 은 얼굴 타원을 남기는 여유폭이다.
    헤어라인이 자연스럽게 이어지도록 얼굴 타원은 조금 깎아서 보호한다.
    """
    h, w = hair_mask.shape[:2]
    face_len = float(np.linalg.norm(face.get("forehead_top") - face.get("chin")))

    m = (hair_mask > 30).astype(np.uint8) * 255
    grow = max(3, int(face_len * halo))
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow)))

    # 참조 스타일의 실루엣도 포함해, 새 헤어가 놓일 자리를 미리 열어둔다.
    if style_alpha is not None:
        s = (style_alpha > 30).astype(np.uint8) * 255
        s = cv2.dilate(s, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow // 2 or 1,) * 2))
        m = cv2.bitwise_or(m, s)

    # 얼굴은 보호. 타원을 조금 깎아 헤어라인 언저리는 다시 그릴 수 있게 둔다.
    keep = np.zeros((h, w), np.uint8)
    cv2.fillPoly(keep, [face.face_oval_polygon], 255)
    shrink = max(3, int(face_len * face_keep))
    keep = cv2.erode(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (shrink, shrink)))
    m = cv2.bitwise_and(m, cv2.bitwise_not(keep))

    return cv2.GaussianBlur(m, (9, 9), 0)


def reference_image(style_rgba: np.ndarray, bg: int = 255) -> np.ndarray:
    """RGBA 컷아웃 → IP-Adapter 참조용 RGB. 투명부는 단색으로 채운다."""
    a = (style_rgba[:, :, 3:4].astype(np.float32) / 255.0)
    rgb = style_rgba[:, :, :3].astype(np.float32)
    out = rgb * a + bg * (1.0 - a)
    return out.astype(np.uint8)


def _fit_square(img: np.ndarray, side: int, pad: int = 0):
    """가로세로를 side 정사각형에 맞춘다. (리사이즈된 이미지, 되돌리기용 정보)"""
    h, w = img.shape[:2]
    s = side / max(h, w)
    nw, nh = int(round(w * s)), int(round(h * s))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((side, side) + img.shape[2:], pad, img.dtype)
    y0, x0 = (side - nh) // 2, (side - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas, (x0, y0, nw, nh, w, h)


def _unfit_square(canvas: np.ndarray, box) -> np.ndarray:
    x0, y0, nw, nh, w, h = box
    crop = canvas[y0:y0 + nh, x0:x0 + nw]
    return cv2.resize(crop, (w, h), interpolation=cv2.INTER_LANCZOS4)


# ─────────────────────────────────────────────────────────────
# 생성 (GPU 필요)
# ─────────────────────────────────────────────────────────────
class DiffusionHairStylist:
    """SD 인페인팅 + IP-Adapter 로 헤어를 다시 그린다.

    torch/diffusers 는 생성자에서만 import 한다. 이 모듈을 불러오는 것만으로는
    무거운 의존성이 필요 없어서, CPU 환경에서도 build_edit_mask 는 그대로 쓸 수 있다.
    """

    def __init__(self, base_model: str = DEFAULT_BASE_MODEL,
                 ip_adapter: bool = True, device: str = None,
                 dtype: str = "fp16"):
        import torch
        from diffusers import StableDiffusionInpaintPipeline

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu" and dtype == "fp16":
            dtype = "fp32"          # CPU에서 fp16은 느리거나 미지원

        torch_dtype = torch.float16 if dtype == "fp16" else torch.float32
        self.device = device
        self.pipe = StableDiffusionInpaintPipeline.from_pretrained(
            base_model, torch_dtype=torch_dtype, safety_checker=None,
        )
        if ip_adapter:
            self.pipe.load_ip_adapter(DEFAULT_IP_ADAPTER_REPO, subfolder="models",
                                      weight_name=DEFAULT_IP_ADAPTER_WEIGHT)
        self.pipe = self.pipe.to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.has_ip_adapter = ip_adapter

    def __call__(self, image_bgr: np.ndarray, edit_mask: np.ndarray,
                 prompt: str, negative_prompt: str = "",
                 reference_bgr: np.ndarray = None,
                 ip_scale: float = 0.6, strength: float = 0.99,
                 steps: int = 30, guidance: float = 7.5,
                 seed: int = 0, side: int = 512) -> np.ndarray:
        """마스크 안쪽만 다시 그린 BGR 이미지를 돌려준다."""
        import torch
        from PIL import Image

        img_sq, box = _fit_square(image_bgr, side)
        mask_sq, _ = _fit_square(edit_mask, side)

        pil_img = Image.fromarray(cv2.cvtColor(img_sq, cv2.COLOR_BGR2RGB))
        pil_mask = Image.fromarray(mask_sq).convert("L")

        kwargs = dict(
            prompt=prompt, negative_prompt=negative_prompt or None,
            image=pil_img, mask_image=pil_mask,
            num_inference_steps=steps, guidance_scale=guidance,
            strength=strength,
            generator=torch.Generator(device=self.device).manual_seed(seed),
        )
        if self.has_ip_adapter and reference_bgr is not None:
            ref_sq, _ = _fit_square(reference_bgr, side, pad=255)
            self.pipe.set_ip_adapter_scale(ip_scale)
            kwargs["ip_adapter_image"] = Image.fromarray(
                cv2.cvtColor(ref_sq, cv2.COLOR_BGR2RGB))

        out = self.pipe(**kwargs).images[0]
        out_bgr = cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)
        generated = _unfit_square(out_bgr, box)

        # 512로 줄였다 키운 결과라 마스크 밖은 원본을 그대로 되돌려 선명도를 지킨다.
        a = (cv2.GaussianBlur(edit_mask, (9, 9), 0).astype(np.float32) / 255.0)[..., None]
        return (generated * a + image_bgr * (1 - a)).astype(np.uint8)


def create_stylist(**kwargs):
    """GPU/의존성이 없으면 None 을 돌려준다(호출부에서 폴백 처리)."""
    try:
        return DiffusionHairStylist(**kwargs)
    except ImportError as exc:
        print(f"[확산] diffusers/torch 가 없습니다({exc}). requirements-gpu.txt 를 설치하세요.")
        return None
    except Exception as exc:
        print(f"[확산] 파이프라인 초기화 실패: {exc}")
        return None
