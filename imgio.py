# -*- coding: utf-8 -*-
"""한글 경로에서도 동작하는 이미지 입출력.

Windows의 cv2.imread/imwrite는 내부적으로 ANSI API로 파일을 열기 때문에
경로에 비ASCII 문자가 하나라도 있으면 실패합니다. 파일은 멀쩡히 존재하는데
imread는 None을, imwrite는 False를 조용히 돌려줘서 원인을 찾기 어렵습니다.
바이트로 직접 읽고/쓰면 경로 해석 단계를 우회할 수 있습니다.
"""
import os

import cv2
import numpy as np


def imread_u(path, flags=cv2.IMREAD_COLOR):
    try:
        buf = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, flags)


def imwrite_u(path, img):
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    buf.tofile(path)
    return True
