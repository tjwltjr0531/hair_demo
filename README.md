# 얼굴형 맞춤 헤어 매치 (MVP)

정면 얼굴 사진을 입력하면 얼굴형을 분류하고, 어울리는 헤어스타일을 추천한 뒤
실제로 사진 위에 합성해서 보여주는 파이프라인입니다.

## 설치

```bash
pip install -r requirements.txt
python generate_assets.py   # 데모용 헤어스타일 PNG + 앵커 좌표 생성 (최초 1회)
```

## 실행

입력 사진은 `input/` 폴더에 넣습니다. 정면을 바라본 얼굴 사진이어야 합니다.

```bash
python main.py --image input/your_photo.jpg --output result.png
python main.py --image input/your_photo.jpg --style short_bob --output result.png
python main.py --list-styles
```

콘솔에 얼굴형 분류 결과, 추천 스타일 순위, 합성 결과 저장 경로가 출력됩니다.
`result_before_after.png`에는 원본과 합성 결과가 나란히 저장됩니다.

## 구조

| 파일 | 역할 |
|---|---|
| `landmarks.py` | mediapipe FaceMesh로 478개 얼굴 랜드마크 추출 |
| `face_shape.py` | 랜드마크 기반 얼굴형(5종) 분류 (학습된 로지스틱회귀) |
| `hair_mask.py` | 기존 머리카락 영역 근사 마스킹 (SelfieSegmentation + 기하학적 휴리스틱) |
| `hair_compositor.py` | 헤어스타일 PNG를 얼굴에 맞춰 워핑 후 합성 |
| `hairstyles.py` | 얼굴형 -> 추천 스타일 매핑 |
| `generate_assets.py` | 데모용 헤어스타일 실루엣 PNG + 앵커 좌표 생성 |

## 알려진 한계 (실서비스 전환 시 교체할 부분)

1. **헤어스타일 에셋**: K-hairstyle(hqset) 라벨에서 추출한 실제 사진 컷아웃을 씁니다
   (`extract_hair_assets.py`). 다만 원천 이미지 압축 해제가 일부만 끝나 있어
   31개 클래스 중 8개 클래스분만 확보돼 있습니다 (여성 6종 36장 / 남성 5종 25장).
2. **헤어 마스킹**: MediaPipe 헤어 세그멘테이션 모델(`models/hair_segmenter.tflite`)을
   사용합니다. 모델 파일이 없으면 기하학적 휴리스틱으로 자동 폴백하는데, 품질 차이가
   매우 크므로 반드시 받아두세요 (`hair_mask.MODEL_URL`).
3. **얼굴형 분류 정확도**: `face_shape.py`는 라벨링된 얼굴 사진 4,053장으로 학습한
   다항 로지스틱회귀이며, 학습에 쓰지 않은 812장 기준 정확도는 **54.6%**입니다
   (5종 무작위 추측 = 20%). 얼굴형별로는 long 66%, square 66%, round 53%,
   heart 51%, oval 37% 순이며, 특징 공간 한가운데에 위치하는 oval이 가장 어렵습니다.
   추가 개선 여지는 아래 순으로 큽니다.
   - **고개 각도(yaw) 보정**: 가로 폭 특징을 쓰기 때문에 고개가 돌아간 사진에서
     폭이 왜곡됩니다. 현재 미보정 상태이며 오차의 상당 부분으로 추정됩니다.
   - **라벨 노이즈**: 얼굴형 라벨은 주관적이라 정답 데이터 자체에 노이즈가 있습니다.
     이 때문에 5종 정확도의 현실적 상한은 60~70%대로 봅니다.
   - 특징을 3개(비율)에서 14개(윤곽선 폭 프로파일 + 길이비 + 턱끝 각도)로 늘렸을 때
     47.5% -> 54.6%로 올랐습니다. 제곱항 추가는 oval을 37%->48%로 올렸지만 heart를
     51%->30%로 무너뜨려 전체적으로 손해라 채택하지 않았습니다.
4. **합성 방식**: affine 워핑 + 알파 블렌딩이라 한계가 분명합니다. 남의 머리 픽셀을
   그대로 늘려 붙이므로 원본의 조명과 모발 질감이 따라오고, 3점 어파인이라 고개 각도를
   반영하지 못합니다. 조명/색 통계 이전과 포아송 블렌딩을 시도했으나 둘 다 실패했고
   (전자는 스타일 고유의 머리색을 덮어써 검은 머리가 은발이 됨, 후자는 얼굴이 어두워짐),
   원인이 파라미터가 아니라 방식에 있음을 확인했습니다.
   기존 머리를 지우는 부분만 LaMa 인페인팅으로 교체해 개선했습니다(아래 참조).
   더 자연스러운 결과가 필요하면 `run_diffusion.py`(확산 인페인팅) 경로를 쓰세요.


## 두 가지 합성 경로

| | `main.py` (어파인) | `run_diffusion.py` (확산) |
|---|---|---|
| 방식 | 컷아웃을 3점 어파인 워핑 후 알파 합성 | 마스크 안을 SD 인페인팅으로 재생성 |
| 하드웨어 | CPU로 충분 (장당 약 6초) | **NVIDIA GPU 필요** |
| 스타일 재현 | 컷아웃 그대로 | 프롬프트 + IP-Adapter 참조 |
| 자연스러움 | 붙여넣은 티가 남음 | 한 장면 안에서 생성되어 경계·조명이 맞음 |

### 어파인 경로 (기본)

```bash
python main.py --image input/photo.jpg --style bob
python main.py --image input/photo.jpg --assets-dir assets/khair/male
python main.py --list-styles
```

기존 머리 제거에 LaMa(ONNX)를 씁니다. `models/lama_fp32.onnx`가 없으면
`cv2.inpaint`로 자동 폴백합니다. 인물 실루엣 바깥만 LaMa에 맡기는데,
전체를 맡기면 모델이 원래 머리를 다시 그려버리기 때문입니다.

### 확산 경로 (GPU)

```bash
pip install -r requirements-gpu.txt
python run_diffusion.py --image input/photo.jpg --style bob
python run_diffusion.py --image input/photo.jpg --style bob --mask-only   # GPU 없이 마스크 확인
```

주요 인자
- `--ip-scale` (기본 0.6) — 참조 컷아웃을 얼마나 따를지. 높이면 스타일 재현↑ 자연스러움↓
- `--halo` (기본 0.22) — 머리 주변으로 다시 그릴 여유. 원본보다 긴 스타일이면 키우세요
- `--no-ip-adapter` — 참조 없이 프롬프트만으로 생성
- `--steps`, `--guidance`, `--seed`

`--mask-only`는 torch 없이 동작하므로, GPU에 올리기 전에 마스크가 맞는지
CPU에서 먼저 확인할 수 있습니다.
