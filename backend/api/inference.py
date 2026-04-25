# ============================================
# api/inference.py - 모델 로드 + 추론 래퍼
# ============================================

import os
import time
from typing import Tuple

import numpy as np
import librosa

import config as train_config
from api.settings import settings


class InferenceEngine:
    """단일 모델 인스턴스를 보유. lifespan에서 1회 초기화."""

    def __init__(self):
        self.model = None
        self.classes: np.ndarray = np.array([])
        self.device: str = 'unknown'

    def load(self):
        # CPU 강제는 TF import 전에 환경변수로 설정해야 효과적
        if settings.force_cpu:
            os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
        os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

        import tensorflow as tf
        from utils import load_model, load_label_classes

        gpus = tf.config.list_physical_devices('GPU')
        self.device = 'GPU' if gpus and not settings.force_cpu else 'CPU'

        self.model = load_model(settings.model_filename)
        self.classes = load_label_classes(settings.label_filename)

        if settings.warmup_on_startup:
            self._warmup()

    def _warmup(self):
        target_len = train_config.SAMPLE_RATE * train_config.DURATION
        # 멜 스펙 shape 추정 (n_mels, frames)
        frames = 1 + target_len // train_config.HOP_LENGTH
        dummy = np.zeros((1, train_config.N_MELS, frames, 1), dtype=np.float32)
        # 입력 frame 수가 모델 expected와 다를 수 있어, 더미 추론은 실제 wav 1개로 대체
        # 가벼운 zero audio → mel 변환
        zero_audio = np.zeros(target_len, dtype=np.float32)
        mel = librosa.feature.melspectrogram(
            y=zero_audio, sr=train_config.SAMPLE_RATE,
            n_mels=train_config.N_MELS, n_fft=train_config.N_FFT,
            hop_length=train_config.HOP_LENGTH,
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)
        normed = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-6)
        x = normed.astype(np.float32)[np.newaxis, ..., np.newaxis]
        self.model.predict(x, verbose=0)

    @staticmethod
    def _extract(audio_path: str) -> Tuple[np.ndarray, float, bool]:
        """오디오 파일에서 정규화된 mel-spec 추출. (feature, original_seconds, truncated) 반환."""
        # 원본 길이 확인 (절단 여부 판단용)
        original_duration = librosa.get_duration(path=audio_path)

        audio, sr = librosa.load(
            audio_path,
            sr=train_config.SAMPLE_RATE,
            duration=train_config.DURATION,
        )

        target_len = train_config.SAMPLE_RATE * train_config.DURATION
        truncated = original_duration > train_config.DURATION
        if len(audio) < target_len:
            audio = np.pad(audio, (0, target_len - len(audio)))
        else:
            audio = audio[:target_len]

        mel = librosa.feature.melspectrogram(
            y=audio, sr=sr,
            n_mels=train_config.N_MELS, n_fft=train_config.N_FFT,
            hop_length=train_config.HOP_LENGTH,
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)
        normed = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-6)
        return normed.astype(np.float32), float(original_duration), truncated

    def predict(self, audio_path: str):
        if self.model is None:
            raise RuntimeError('모델이 로드되지 않았습니다.')

        feat, duration, truncated = self._extract(audio_path)
        x = feat[np.newaxis, ..., np.newaxis]

        t0 = time.perf_counter()
        probs = self.model.predict(x, verbose=0)[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000

        k = min(settings.top_k, len(self.classes))
        top_idx = np.argsort(probs)[::-1][:k]
        top = [
            {'label': str(self.classes[i]), 'confidence': float(probs[i])}
            for i in top_idx
        ]
        return {
            'top_k': top,
            'inference_ms': round(elapsed_ms, 2),
            'audio_seconds': round(duration, 3),
            'truncated': truncated,
        }


engine = InferenceEngine()
