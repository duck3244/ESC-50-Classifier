# ============================================
# config.py - 프로젝트 설정 파일
# ============================================

from pathlib import Path

# 모든 경로는 backend/ 디렉터리 기준 절대경로로 해석.
# CWD가 어디든 일관되게 동작.
BASE_DIR = Path(__file__).resolve().parent

# 오디오 설정
SAMPLE_RATE = 22050
DURATION = 5  # 초
N_MELS = 128
HOP_LENGTH = 512
N_FFT = 2048

# 데이터셋 경로
DATA_PATH = str(BASE_DIR / 'ESC-50-master')
AUDIO_PATH = str(BASE_DIR / 'ESC-50-master' / 'audio')
META_PATH = str(BASE_DIR / 'ESC-50-master' / 'meta' / 'esc50.csv')

# 모델 학습 설정
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001
RANDOM_STATE = 42

# ESC-50 공식 평가 프로토콜: fold 1~5 중 하나를 테스트로 사용
TEST_FOLD = 5

# 데이터 증강 (SpecAugment) — 학습 시에만 적용
USE_SPEC_AUGMENT = True
FREQ_MASK_PARAM = 15      # 마스킹 가능한 최대 mel band 수
TIME_MASK_PARAM = 30      # 마스킹 가능한 최대 time step 수
NUM_FREQ_MASKS = 2
NUM_TIME_MASKS = 2

# 특징 캐시
USE_FEATURE_CACHE = True
CACHE_PATH = str(BASE_DIR / 'cache')

# 모델 저장 경로
MODEL_SAVE_PATH = str(BASE_DIR / 'models')
MODEL_NAME = 'esc50_model.h5'
