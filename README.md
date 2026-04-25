# ESC-50 환경 소리 분류 시스템

ESC-50 데이터셋(50개 환경 소리 카테고리)을 분류하는 풀스택 딥러닝 애플리케이션. **TensorFlow CNN + FastAPI + Vue 3** 구조로 학습 파이프라인과 추론 웹 서비스를 모두 제공한다.

![Demo](demo.png)

## 프로젝트 소개

ESC-50(Environmental Sound Classification)은 5초 길이의 환경 소리 2,000개를 50개 클래스(동물, 자연, 인간, 실내/실외, 도시 소리)로 분류하는 데이터셋이다. 본 프로젝트는 다음 두 트랙을 제공한다.

- **학습 파이프라인 (오프라인)** — Mel-spectrogram + SpecAugment + CNN으로 모델을 학습한다.
- **추론 웹 서비스 (온라인)** — FastAPI 서버가 학습된 모델을 메모리에 상주시키고, Vue 3 SPA가 브라우저에서 오디오를 업로드하여 top-K 분류 결과를 시각화한다.

### ESC-50 데이터셋 정보

| 항목 | 값 |
|------|-----|
| 총 샘플 수 | 2,000개 (클래스당 40개) |
| 클래스 수 | 50개 |
| 오디오 길이 | 5초 |
| 샘플링 레이트 | 44.1 kHz |
| 평가 프로토콜 | 5-fold cross-validation (본 프로젝트는 fold 5를 테스트로 사용) |

## 주요 기능

- **풀스택 구성**: TensorFlow 학습 → FastAPI 추론 API → Vue 3 프론트엔드
- **Mel-spectrogram 특징 추출**: librosa 기반 오디오 전처리 + 샘플별 z-score 정규화
- **SpecAugment 데이터 증강**: 학습 시 주파수/시간 마스킹을 적용하는 커스텀 Keras 레이어
- **특징 캐싱**: 전처리 결과를 NPZ 캐시로 저장(설정 해시 기반 자동 무효화)하여 재학습 가속
- **CNN 분류기**: Conv2D 4블록(32/64/128/256) + GlobalAveragePooling2D + Dense
- **자동 학습 관리**: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint 콜백
- **추론 서버**: 모델 1회 로드 + 워밍업, 안전한 tempfile 처리, 업로드 크기 제한
- **타입 안전 프론트엔드**: TypeScript + Pydantic 스키마와 일치하는 인터페이스

## 프로젝트 구조

```
ESC-50-Classifier/
├── backend/
│   ├── api/                      # FastAPI 추론 서버
│   │   ├── server.py             # 앱 + lifespan(모델 로드) + 예외 핸들러
│   │   ├── routes.py             # /api/health, /api/classes, /api/predict
│   │   ├── inference.py          # InferenceEngine (싱글톤)
│   │   ├── schemas.py            # Pydantic 요청/응답 모델
│   │   └── settings.py           # 환경변수 기반 API 설정
│   ├── ESC-50-master/            # 데이터셋 (audio/, meta/esc50.csv)
│   ├── cache/                    # 전처리 캐시 (자동 생성)
│   ├── models/                   # 학습된 모델 (자동 생성)
│   │   ├── best_model.h5
│   │   ├── esc50_model.h5
│   │   └── label_classes.npy
│   ├── config.py                 # 학습/전처리 하이퍼파라미터
│   ├── data_loader.py            # DataLoader 클래스
│   ├── model.py                  # ESC50Model + SpecAugment
│   ├── trainer.py                # Trainer 클래스
│   ├── predictor.py              # Predictor 클래스 (CLI 추론용)
│   ├── utils.py                  # 시드, 모델 저장/로드, 시각화
│   ├── main.py                   # 학습 파이프라인 진입점
│   └── requirements.txt
│
├── frontend/                     # Vue 3 + TypeScript SPA
│   ├── src/
│   │   ├── api/client.ts         # 백엔드 호출 + 타입 정의
│   │   ├── components/
│   │   │   ├── FileUpload.vue
│   │   │   └── PredictionResult.vue
│   │   ├── App.vue
│   │   └── main.ts
│   ├── vite.config.ts            # /api → :8001 프록시
│   └── package.json
│
├── docs/
│   ├── architecture.md           # 시스템 아키텍처 문서
│   └── uml.md                    # UML 다이어그램 (Mermaid)
│
├── README.md
└── LICENSE
```

## 설치 방법

### 1. 저장소 클론

```bash
git clone <repository-url> ESC-50-Classifier
cd ESC-50-Classifier
```

### 2. 데이터셋 준비

ESC-50 데이터셋을 `backend/` 하위에 배치한다.

```bash
cd backend
git clone https://github.com/karolpiczak/ESC-50.git ESC-50-master
cd ..
```

또는 [ESC-50 공식 저장소](https://github.com/karolpiczak/ESC-50)에서 직접 다운로드.

### 3. 백엔드 환경 구성

```bash
cd backend
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

#### 시스템 요구사항

- Python 3.9 이상
- TensorFlow 2.10.x (requirements 명시)
- 최소 8GB RAM (16GB 권장)
- GPU 사용 시 CUDA 호환 GPU (선택)
- librosa 의존성: ffmpeg 권장 (`sudo apt-get install ffmpeg` / `brew install ffmpeg`)

### 4. 프론트엔드 환경 구성

```bash
cd frontend
npm install
```

Node.js 18 이상 권장.

## 사용 방법

### A. 모델 학습

```bash
cd backend
python main.py
```

다음 6단계를 수행한다.

1. 시드 고정 (재현성)
2. 데이터 로드 및 전처리 (캐시 활용)
3. 모델 생성 및 컴파일
4. 학습 (EarlyStopping/ReduceLROnPlateau/ModelCheckpoint)
5. 테스트 셋 평가
6. 학습 곡선 그래프 + 모델 + 라벨 인코더 저장

### B. 추론 웹 서비스 실행

**터미널 1 — API 서버**

```bash
cd backend
python -m uvicorn api.server:app --host 127.0.0.1 --port 8001
```

**터미널 2 — 프론트엔드 개발 서버**

```bash
cd frontend
npm run dev
```

브라우저에서 `http://localhost:5173` 접속 → 오디오 파일을 드래그&드롭 → top-K 결과 확인.

### C. 프로그래밍 방식 추론 (CLI)

아래 코드는 `backend/` 디렉터리를 작업 경로로 두고 실행한다 (모듈이 `backend/` 하위에 있기 때문).

```python
# 실행 위치: backend/
from utils import load_model, load_label_classes
from predictor import Predictor
from data_loader import DataLoader

model = load_model('best_model.h5')
data_loader = DataLoader()
data_loader.load_metadata()
data_loader.prepare_data()

predictor = Predictor(model, data_loader.label_encoder)
pred_class, confidence = predictor.predict('path/to/audio.wav')
print(f"예측: {pred_class} ({confidence:.2%})")

results = predictor.predict_batch(['a.wav', 'b.wav'])
for r in results:
    print(r)
```

## API 엔드포인트

기본 호스트: `http://127.0.0.1:8001`

| 메서드 | 경로 | 설명 |
|--------|------|------|
| GET  | `/api/health`  | 모델 로드 상태, 디바이스(GPU/CPU), 클래스 수 |
| GET  | `/api/classes` | 50개 클래스 라벨 리스트 |
| POST | `/api/predict` | 오디오 파일(multipart) → top-K 분류 결과 |

### `/api/predict` 응답 예시

```json
{
  "top_k": [
    { "label": "dog", "confidence": 0.87 },
    { "label": "cat", "confidence": 0.06 }
  ],
  "inference_ms": 78.4,
  "audio_seconds": 5.0,
  "truncated": false
}
```

### 에러 응답 형식

```json
{ "error": { "code": "FILE_TOO_LARGE", "message": "10MB를 초과합니다" } }
```

| 상태 | 의미 |
|------|------|
| 400 | 빈 파일 |
| 413 | 10MB 초과 |
| 422 | 오디오 디코딩 실패 |
| 503 | 모델 미로드 |

## 모델 아키텍처

```
Input (128, 216, 1)  ← Mel-spectrogram
    ↓
SpecAugment (학습 시에만 적용)
    ↓
Conv2D(32)  → BatchNorm → MaxPool → Dropout(0.25)
Conv2D(64)  → BatchNorm → MaxPool → Dropout(0.25)
Conv2D(128) → BatchNorm → MaxPool → Dropout(0.25)
Conv2D(256) → BatchNorm → MaxPool → Dropout(0.25)
    ↓
GlobalAveragePooling2D
    ↓
Dense(128) → BatchNorm → Dropout(0.5)
    ↓
Dense(50, softmax)
```

### 특징 추출 파이프라인

| 단계 | 출력 형태 |
|------|-----------|
| 오디오 로드 (`librosa.load`, sr=22050) | `(110250,)` 5초 |
| Mel-spectrogram (n_mels=128, n_fft=2048, hop=512) | `(128, 216)` |
| Power → dB 변환 | `(128, 216)` |
| 샘플별 z-score 정규화 | `(128, 216)` |
| 모델 입력 (배치/채널 차원 추가) | `(N, 128, 216, 1)` |

## 설정 커스터마이징

### `backend/config.py` — 학습/전처리 설정

```python
SAMPLE_RATE = 22050
DURATION = 5
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512

BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001
TEST_FOLD = 5

USE_SPEC_AUGMENT = True
USE_FEATURE_CACHE = True
```

### `backend/api/settings.py` — API 런타임 설정

`.env` 파일이나 환경변수(`ESC50_` 접두사)로 오버라이드 가능.

```bash
# 예시 .env
ESC50_HOST=0.0.0.0
ESC50_PORT=8001
ESC50_FORCE_CPU=true
ESC50_TOP_K=5
ESC50_MAX_UPLOAD_BYTES=10485760
```

## 성능

| 항목 | 값 |
|------|-----|
| 모델 크기 | 5.3 MB (H5) |
| 학습 데이터 | 1,600 samples (folds 1-4) |
| 테스트 데이터 | 400 samples (fold 5) |
| 기대 검증 정확도 | 75-85% |
| 추론 지연 | ~50-100 ms / 파일 (CPU) |
| 학습 시간 | GPU 기준 약 20-30분 (50 epochs) |

### 성능 향상 아이디어

1. 추가 데이터 증강 (mixup, time-stretch, pitch-shift)
2. 사전 학습 모델 전이 학습 (PANNs, AST 등)
3. 모델 앙상블
4. 하이퍼파라미터 튜닝 (학습률, dropout, SpecAugment 강도)

## 문제 해결

### 메모리 부족

`backend/config.py`에서 배치 크기를 줄인다.

```python
BATCH_SIZE = 16  # 또는 8
```

### GPU 메모리 오류

`backend/main.py` 상단에 추가:

```python
import tensorflow as tf
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    tf.config.experimental.set_memory_growth(gpus[0], True)
```

### 캐시 무효화

`config.py`의 전처리 파라미터를 변경하면 자동으로 새 캐시 키가 생성된다. 강제 재생성이 필요하면 `backend/cache/` 디렉터리를 삭제한다.

### librosa / ffmpeg 설치

```bash
# Ubuntu/Debian
sudo apt-get install ffmpeg

# macOS
brew install ffmpeg
```

### CORS / 프록시

프론트엔드 개발 서버는 `vite.config.ts`에서 `/api/*` 요청을 `http://127.0.0.1:8001`로 프록시한다. 백엔드 포트를 바꾸려면 `vite.config.ts`도 함께 수정한다.

## 문서

상세한 시스템 설계는 다음 문서를 참고한다.

- [docs/architecture.md](docs/architecture.md) — 시스템 아키텍처, 데이터 흐름, 핵심 컴포넌트
- [docs/uml.md](docs/uml.md) — 클래스/시퀀스/컴포넌트/상태 다이어그램 (Mermaid)

## 라이선스

본 프로젝트는 [LICENSE](LICENSE) 파일에 명시된 조건을 따른다. ESC-50 데이터셋은 [원 저장소의 라이선스](https://github.com/karolpiczak/ESC-50#license)를 따른다.
