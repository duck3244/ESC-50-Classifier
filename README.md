# ESC-50 환경 소리 분류 프로젝트

TensorFlow 2.0을 사용한 ESC-50 데이터셋 환경 소리 분류 딥러닝 프로젝트입니다.

## 📋 목차

- [프로젝트 소개](#프로젝트-소개)
- [주요 기능](#주요-기능)
- [프로젝트 구조](#프로젝트-구조)
- [설치 방법](#설치-방법)
- [데이터셋 준비](#데이터셋-준비)
- [사용 방법](#사용-방법)
- [모델 아키텍처](#모델-아키텍처)
- [성능](#성능)
- [커스터마이징](#커스터마이징)
- [문제 해결](#문제-해결)
- [라이센스](#라이센스)

## 🎯 프로젝트 소개

ESC-50(Environmental Sound Classification)은 50개 클래스의 환경 소리를 분류하는 데이터셋입니다. 이 프로젝트는 Mel-spectrogram과 CNN(Convolutional Neural Network)을 사용하여 오디오 분류를 수행합니다.

### ESC-50 데이터셋 정보

- **총 샘플 수**: 2,000개 (클래스당 40개)
- **클래스 수**: 50개
- **오디오 길이**: 5초
- **샘플링 레이트**: 44.1kHz
- **카테고리**: 동물, 자연 소리, 인간 소리, 실내/실외 소리, 도시 소리

## ✨ 주요 기능

- **Mel-spectrogram 기반 특징 추출**: librosa를 사용한 오디오 전처리
- **CNN 모델**: 4개의 컨볼루션 블록으로 구성된 딥러닝 모델
- **자동 학습 관리**: EarlyStopping, ReduceLROnPlateau 콜백 지원
- **모듈화 설계**: 기능별로 분리된 클린 코드 구조
- **예측 기능**: 단일 파일 및 배치 예측 지원
- **시각화**: 학습 과정 그래프 자동 생성

## 📁 프로젝트 구조

```
ESC-50-Classifier/
│
├── config.py              # 프로젝트 설정 및 하이퍼파라미터
├── data_loader.py         # 데이터 로딩 및 전처리
├── model.py               # CNN 모델 정의
├── trainer.py             # 모델 학습 관리
├── utils.py               # 유틸리티 함수
├── predictor.py           # 예측 클래스
├── main.py                # 메인 실행 파일
├── requirements.txt       # 필요한 라이브러리
├── README.md              # 프로젝트 문서
│
├── ESC-50-master/         # 데이터셋 폴더
│   ├── audio/             # 오디오 파일들
│   └── meta/              # 메타데이터
│       └── esc50.csv
│
├── models/                # 저장된 모델 (자동 생성)
│   ├── esc50_model.h5
│   └── best_model.h5
│
└── training_history.png   # 학습 결과 그래프
```

## 🔧 설치 방법

### 1. 가상 환경 생성 (권장)

```bash
# Python 가상 환경 생성
python -m venv venv

# 가상 환경 활성화
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 2. 필요한 라이브러리 설치

```bash
pip install -r requirements.txt
```

또는 개별 설치:

```bash
pip install tensorflow>=2.0.0
pip install numpy>=1.19.0
pip install pandas>=1.1.0
pip install librosa>=0.8.0
pip install matplotlib>=3.3.0
pip install scikit-learn>=0.23.0
```

### 3. 시스템 요구사항

- Python 3.7 이상
- TensorFlow 2.0 이상
- 최소 8GB RAM (16GB 권장)
- GPU 사용 시: CUDA 호환 GPU (선택사항)

## 📦 데이터셋 준비

### 1. ESC-50 데이터셋 다운로드

```bash
# GitHub에서 다운로드
git clone https://github.com/karolpiczak/ESC-50.git ESC-50-master
```

또는 [ESC-50 공식 저장소](https://github.com/karolpiczak/ESC-50)에서 직접 다운로드

### 2. 데이터셋 배치

다운로드한 `ESC-50-master` 폴더를 프로젝트 루트 디렉토리에 배치합니다.

```
ESC-50-Classifier/
├── ESC-50-master/
│   ├── audio/
│   └── meta/
└── (기타 프로젝트 파일들)
```

## 🚀 사용 방법

### 전체 파이프라인 실행

```bash
python main.py
```

이 명령은 다음 과정을 자동으로 수행합니다:
1. 데이터 로드 및 전처리
2. 모델 생성 및 컴파일
3. 모델 학습
4. 모델 평가
5. 결과 시각화 및 저장

### 개별 모듈 사용

#### 1. 데이터 전처리만 수행

```python
from data_loader import DataLoader

# 데이터 로더 초기화
data_loader = DataLoader()
data_loader.load_metadata()

# 데이터 준비
X_train, X_test, y_train, y_test = data_loader.prepare_data()
```

#### 2. 모델만 생성

```python
from model import ESC50Model

# 모델 생성
esc_model = ESC50Model()
model = esc_model.build(input_shape=(128, 216, 1), num_classes=50)
esc_model.compile()
```

#### 3. 저장된 모델로 예측

```python
from utils import load_model
from predictor import Predictor
from data_loader import DataLoader

# 모델 로드
model = load_model('esc50_model.h5')

# 데이터 로더로 레이블 인코더 준비
data_loader = DataLoader()
data_loader.load_metadata()
data_loader.prepare_data()

# 예측기 생성
predictor = Predictor(model, data_loader.label_encoder)

# 단일 파일 예측
pred_class, confidence = predictor.predict('path/to/audio.wav')
print(f"예측 클래스: {pred_class}")
print(f"확신도: {confidence:.2%}")

# 배치 예측
files = ['audio1.wav', 'audio2.wav', 'audio3.wav']
results = predictor.predict_batch(files)
for result in results:
    print(result)
```

#### 4. 커스텀 학습

```python
from data_loader import DataLoader
from model import ESC50Model
from trainer import Trainer
from utils import plot_training_history, save_model

# 데이터 준비
data_loader = DataLoader()
data_loader.load_metadata()
X_train, X_test, y_train, y_test = data_loader.prepare_data()

# 모델 생성
esc_model = ESC50Model()
num_classes = len(data_loader.label_encoder.classes_)
model = esc_model.build(X_train.shape[1:], num_classes)
esc_model.compile(learning_rate=0.0005)  # 커스텀 학습률

# 학습
trainer = Trainer(model)
history = trainer.train(
    X_train, y_train, 
    X_test, y_test,
    epochs=100,  # 커스텀 에포크
    batch_size=64  # 커스텀 배치 크기
)

# 평가 및 저장
trainer.evaluate(X_test, y_test)
plot_training_history(history)
save_model(model, 'custom_model.h5')
```

## 🏗️ 모델 아키텍처

### CNN 구조

```
Input (128, 216, 1) - Mel-spectrogram
    ↓
Conv2D(32) → BatchNorm → MaxPool → Dropout(0.25)
    ↓
Conv2D(64) → BatchNorm → MaxPool → Dropout(0.25)
    ↓
Conv2D(128) → BatchNorm → MaxPool → Dropout(0.25)
    ↓
Conv2D(256) → BatchNorm → MaxPool → Dropout(0.25)
    ↓
Flatten
    ↓
Dense(512) → BatchNorm → Dropout(0.5)
    ↓
Dense(256) → BatchNorm → Dropout(0.5)
    ↓
Dense(50, softmax) - Output
```

### 특징 추출

- **입력**: 5초 오디오 (22.05kHz)
- **Mel-spectrogram**: 128 mel bands
- **FFT 크기**: 2048
- **Hop 길이**: 512
- **출력 크기**: (128, 216)

## 📊 성능

### 기대 성능

- **학습 정확도**: ~85-90%
- **검증 정확도**: ~75-85%
- **학습 시간**: GPU 기준 약 20-30분 (50 epochs)

### 성능 향상 팁

1. **데이터 증강**: 오디오 증강 기법 추가
2. **앙상블**: 여러 모델 조합
3. **전이 학습**: 사전 학습된 모델 활용
4. **하이퍼파라미터 튜닝**: learning rate, dropout 비율 조정

## ⚙️ 커스터마이징

### config.py에서 설정 변경

```python
# 오디오 설정
SAMPLE_RATE = 22050  # 샘플링 레이트
DURATION = 5         # 오디오 길이 (초)
N_MELS = 128         # Mel bands 수

# 학습 설정
BATCH_SIZE = 32      # 배치 크기
EPOCHS = 50          # 에포크 수
LEARNING_RATE = 0.001  # 학습률
```

### 모델 구조 수정

`model.py`의 `ESC50Model` 클래스에서 레이어를 추가하거나 수정:

```python
# 예: 더 많은 필터 사용
layers.Conv2D(512, (3, 3), activation='relu'),
```

### 데이터 증강 추가

`data_loader.py`의 `extract_features` 메서드에 증강 추가:

```python
# Time stretching
audio = librosa.effects.time_stretch(audio, rate=1.1)

# Pitch shifting
audio = librosa.effects.pitch_shift(audio, sr=sr, n_steps=2)
```

## 🔍 문제 해결

### 메모리 부족 오류

```python
# config.py에서 배치 크기 줄이기
BATCH_SIZE = 16  # 또는 8
```

### librosa 설치 오류

```bash
# ffmpeg 설치 필요 (오디오 처리용)
# Ubuntu/Debian
sudo apt-get install ffmpeg

# macOS
brew install ffmpeg

# Windows
# https://ffmpeg.org/download.html 에서 다운로드
```

### GPU 메모리 오류

```python
# main.py 상단에 추가
import tensorflow as tf
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    tf.config.experimental.set_memory_growth(gpus[0], True)
```

### 데이터셋 경로 오류

```python
# config.py에서 경로 수정
DATA_PATH = 'your/custom/path/ESC-50-master'
```

---
