# ============================================
# config.py - 프로젝트 설정 파일
# ============================================

import os

# 오디오 설정
SAMPLE_RATE = 22050
DURATION = 5  # 초
N_MELS = 128
HOP_LENGTH = 512
N_FFT = 2048

# 데이터셋 경로
DATA_PATH = 'ESC-50-master'
AUDIO_PATH = os.path.join(DATA_PATH, 'audio')
META_PATH = os.path.join(DATA_PATH, 'meta', 'esc50.csv')

# 모델 학습 설정
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001
TEST_SIZE = 0.2
RANDOM_STATE = 42

# 모델 저장 경로
MODEL_SAVE_PATH = 'models'
MODEL_NAME = 'esc50_model.h5'