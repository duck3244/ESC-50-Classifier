# ESC-50 Classifier 아키텍처

## 1. 개요

ESC-50 데이터셋(50개 환경 소리 카테고리, 2,000개 오디오 파일)을 분류하는 풀스택 딥러닝 애플리케이션이다. CNN과 Mel-spectrogram 특징 추출을 사용하며, FastAPI 백엔드와 Vue 3 프론트엔드로 구성된다.

### 기술 스택

| 영역 | 기술 |
|------|------|
| 모델 | TensorFlow 2.10+, Keras |
| 오디오 처리 | librosa 0.10+ |
| API 서버 | FastAPI, Uvicorn, Pydantic |
| 프론트엔드 | Vue 3 (Composition API), TypeScript, Vite |
| 스타일 | Tailwind CSS 3 |
| 데이터셋 | ESC-50 (5초 길이 WAV, 44.1 kHz, 50 클래스) |

---

## 2. 프로젝트 구조

```
ESC-50-Classifier/
├── backend/
│   ├── api/                      # FastAPI 서버 (추론 전용)
│   │   ├── server.py             # FastAPI 앱 + lifespan + 예외 핸들러
│   │   ├── routes.py             # /api/health, /api/classes, /api/predict
│   │   ├── inference.py          # InferenceEngine (싱글톤)
│   │   ├── schemas.py            # Pydantic 요청/응답 모델
│   │   └── settings.py           # 환경변수 기반 API 설정
│   ├── ESC-50-master/            # 데이터셋 (audio/, meta/esc50.csv)
│   ├── cache/                    # 전처리된 mel-spectrogram NPZ 캐시
│   ├── models/                   # 학습된 모델(.h5) + label_classes.npy
│   ├── config.py                 # 학습 하이퍼파라미터/경로 상수
│   ├── data_loader.py            # DataLoader: 오디오 로드/특징 추출/분할
│   ├── model.py                  # ESC50Model + SpecAugment 커스텀 레이어
│   ├── trainer.py                # Trainer: 학습 + 콜백 + 평가
│   ├── predictor.py              # Predictor: 학습된 모델로 추론
│   ├── utils.py                  # 시드 고정, 모델 저장/로드, 시각화
│   ├── main.py                   # 학습 파이프라인 진입점
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── api/client.ts         # 백엔드 API 호출 + 타입 정의
│   │   ├── components/
│   │   │   ├── FileUpload.vue    # 드래그&드롭 파일 업로드
│   │   │   └── PredictionResult.vue  # 결과 표시
│   │   ├── App.vue               # 루트 컴포넌트
│   │   └── main.ts
│   ├── vite.config.ts            # /api → :8001 프록시
│   └── package.json
└── docs/
    ├── architecture.md           # (현재 문서)
    └── uml.md
```

---

## 3. 시스템 레이어

본 프로젝트는 **학습 파이프라인**과 **추론 서비스**를 분리한 2-트랙 구조이다.

### 3.1 학습 파이프라인 (오프라인)

`backend/main.py`가 진입점이며, 6단계로 구성된다.

```
[main.py]
   ↓
1. utils.set_seeds()           # 재현성 확보
2. DataLoader.prepare_data()   # 메타데이터 로드 → 특징 추출 → 폴드 분할
3. ESC50Model.build/compile()  # CNN 모델 생성
4. Trainer.train()             # EarlyStopping/ReduceLROnPlateau/Checkpoint
5. Trainer.evaluate()          # 테스트 셋 손실/정확도
6. utils.save_model()          # H5 저장 + 라벨 인코더 저장 + 학습 곡선 그래프
```

### 3.2 추론 서비스 (온라인)

`backend/api/server.py`가 진입점이며, FastAPI 앱이 시작 시 모델을 1회 로드하여 메모리에 상주시킨다(`InferenceEngine` 싱글톤).

```
[Vite dev server :5173]
        │ (HTTP, /api → 프록시)
        ↓
[FastAPI :8001]
   ├─ GET  /api/health    → 모델 로드 상태/디바이스/클래스 수
   ├─ GET  /api/classes   → 50개 클래스 라벨
   └─ POST /api/predict   → 오디오 업로드 → top-K 분류 결과
```

---

## 4. 핵심 컴포넌트

### 4.1 백엔드 코어

#### `DataLoader` (backend/data_loader.py:7)
- ESC-50 메타데이터(CSV) 로드 및 폴드 기반 train/test 분할
- 오디오 → mel-spectrogram(128 × 216) 변환 + 샘플별 z-score 정규화
- `_cache_key()`로 설정 해시를 만들어 NPZ 캐시 재사용 (`USE_FEATURE_CACHE=True`)

#### `ESC50Model` (backend/model.py:72)
- 입력 `(128, 216, 1)` mel-spectrogram → 출력 `(50,)` softmax
- 구조: SpecAugment → Conv2D 4블록(32/64/128/256) + BN/MaxPool/Dropout(0.25) → GlobalAveragePooling2D → Dense(128) + Dropout(0.5) → Dense(50, softmax)
- Adam(lr=0.001) + sparse_categorical_crossentropy

#### `SpecAugment` (backend/model.py:12)
- `keras.layers.Layer`를 상속한 커스텀 학습-시 데이터 증강 레이어
- 주파수 마스킹 + 시간 마스킹을 무작위로 적용 (`training=True`에서만)
- `@keras.utils.register_keras_serializable(package='esc50')`로 등록되어 `load_model` 시 자동 복원

#### `Trainer` (backend/trainer.py:11)
- `EarlyStopping(patience=10)`, `ReduceLROnPlateau`, `ModelCheckpoint(best_model.h5)` 콜백 묶음
- `train()` / `evaluate()` 두 메서드만 노출하는 단순 래퍼

#### `Predictor` (backend/predictor.py:9)
- 학습된 모델 + LabelEncoder를 받아 단일 파일/배치 추론
- 내부적으로 `DataLoader.extract_features()` 재사용 (전처리 일관성 보장)

### 4.2 API 레이어

#### `InferenceEngine` (backend/api/inference.py:16)
- **싱글톤** (`engine = InferenceEngine()` at module level)
- `load()`: 모델/라벨 로드, GPU/CPU 감지, 옵션에 따라 더미 입력으로 워밍업
- `_extract()`: 오디오 → mel-spectrogram (5초 초과 시 truncated 플래그)
- `predict()`: 추론 실행 + 시간 측정 + top-K 정렬

#### `routes.py` 엔드포인트
| 메서드 | 경로 | 응답 모델 | 비고 |
|--------|------|----------|------|
| GET  | `/api/health`   | `HealthResponse`  | 상태/디바이스/클래스 수 |
| GET  | `/api/classes`  | `ClassesResponse` | 503 if 모델 미로드 |
| POST | `/api/predict`  | `PredictResponse` | 10MB 제한, tempfile 사용 |

#### `APISettings` (backend/api/settings.py:8)
- `pydantic-settings` 기반, `.env`의 `ESC50_*` 접두사 변수 자동 매핑
- 호스트/포트, 모델 파일명, CPU 강제, 워밍업 여부, 업로드 한도, top-K

### 4.3 프론트엔드

#### `App.vue` (루트)
- 반응형 상태: `health`, `file`, `audioUrl`, `result`, `loading`, `error`
- `onMounted`에서 `/api/health` 호출 → 헤더에 상태 점등 표시
- 자식 컴포넌트 2개 사용

#### `FileUpload.vue`
- 드래그&드롭 + 파일 입력 모두 지원
- `select` 이벤트로 부모에 `File` 객체 전달

#### `PredictionResult.vue`
- 추론 시간 / 오디오 길이 / 절단 경고 표시
- top-K 결과를 신뢰도 막대그래프로 시각화

#### `api/client.ts`
- 타입 안전한 fetch 래퍼
- `ApiException`으로 백엔드 `ErrorResponse` 구조를 래핑

---

## 5. 데이터 흐름

### 5.1 학습 시 데이터 흐름

```
ESC-50-master/audio/*.wav
        ↓ librosa.load(sr=22050)
   audio (110,250 samples, 5s)
        ↓ librosa.feature.melspectrogram(n_mels=128, n_fft=2048, hop_length=512)
   mel power (128, 216)
        ↓ librosa.power_to_db
   mel dB (128, 216)
        ↓ z-score 정규화 (샘플별)
   features (128, 216) → 캐시(NPZ)
        ↓ fold 5 분할
   X_train (1600, 128, 216, 1) / X_test (400, 128, 216, 1)
        ↓ Trainer.train()
   best_model.h5 + label_classes.npy
```

### 5.2 추론 시 데이터 흐름

```
[브라우저] 사용자가 오디오 파일 선택
    ↓ POST /api/predict (multipart/form-data)
[FastAPI] routes.predict()
    ├─ 파일 크기 검사 (≤10MB)
    └─ tempfile.NamedTemporaryFile에 저장 (경로 주입 방지)
        ↓
[InferenceEngine.predict()]
    ├─ _extract(tmp_path) → (mel (128,216), duration, truncated)
    ├─ reshape → (1, 128, 216, 1)
    ├─ model.predict(x) → (1, 50) softmax
    └─ top-K 정렬 + inference_ms 측정
        ↓
[FastAPI] PredictResponse 직렬화
    ↓ JSON 응답
[브라우저] PredictionResult.vue가 막대그래프로 렌더
    ↓
[FastAPI] tempfile 삭제
```

---

## 6. 설정 관리

| 파일 | 책임 |
|------|------|
| `backend/config.py` | 학습/전처리 하이퍼파라미터 (오디오, 모델, 증강, 캐시) |
| `backend/api/settings.py` | API 런타임 설정 (서버, 업로드 한도, 디바이스) |
| `frontend/vite.config.ts` | 개발 서버 포트(5173) + `/api` 프록시 → `127.0.0.1:8001` |

학습/추론에서 동일한 전처리 파라미터(`SAMPLE_RATE`, `N_MELS`, `N_FFT`, `HOP_LENGTH` 등)가 사용되도록 API 레이어가 `backend/config.py`를 import한다.

---

## 7. 보안 및 에러 처리

**백엔드**
- 사용자가 제공한 경로를 사용하지 않고 `tempfile.NamedTemporaryFile`로 안전한 임시 파일 생성
- 업로드 크기 제한 10MB (`max_upload_bytes`)
- 빈 파일 → 400, 디코딩 실패 → 422, 모델 미로드 → 503
- `HTTPException`을 표준화된 `ErrorResponse {error: {code, message}}`로 매핑

**프론트엔드**
- `ApiException`으로 구조화된 에러 처리
- 추론 중 버튼 비활성화 + 에러 메시지 박스
- `URL.revokeObjectURL`로 Blob URL 정리

---

## 8. 배포 및 실행

### 백엔드
```bash
cd backend
pip install -r requirements.txt
# 학습
python main.py
# API 서버
python -m uvicorn api.server:app --host 127.0.0.1 --port 8001
```

### 프론트엔드
```bash
cd frontend
npm install
npm run dev   # http://localhost:5173
```

---

## 9. 성능 특성

| 항목 | 값 |
|------|-----|
| 모델 크기 | 5.3 MB (H5) |
| 학습 데이터 | 1,600 samples (folds 1-4) |
| 테스트 데이터 | 400 samples (fold 5) |
| 추론 지연 | ~50-100 ms / 파일 (CPU) |
| 워밍업 | 시작 시 더미 입력으로 그래프 컴파일 |
| 캐시 키 | 전처리 설정값 해시 → 학습 재실행 가속 |
