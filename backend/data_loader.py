# ============================================
# data_loader.py - 데이터 로딩 및 전처리
# ============================================

import os
import hashlib
import numpy as np
import pandas as pd
import librosa
from sklearn.preprocessing import LabelEncoder
import config


class DataLoader:
    """ESC-50 데이터셋 로더 및 전처리"""

    def __init__(self, data_path=None):
        self.data_path = data_path or config.DATA_PATH
        self.audio_path = config.AUDIO_PATH
        self.meta_path = config.META_PATH
        self.metadata = None
        self.label_encoder = LabelEncoder()

    def load_metadata(self):
        """메타데이터 로드"""
        self.metadata = pd.read_csv(self.meta_path)
        print(f"총 샘플 수: {len(self.metadata)}")
        print(f"클래스 수: {self.metadata['category'].nunique()}")
        print(f"Fold 분포: {dict(self.metadata['fold'].value_counts().sort_index())}")
        return self.metadata

    @staticmethod
    def _normalize(mel_spec_db):
        """Per-sample 평균/표준편차 정규화"""
        mean = mel_spec_db.mean()
        std = mel_spec_db.std()
        return (mel_spec_db - mean) / (std + 1e-6)

    def extract_features(self, file_path):
        """오디오 파일에서 정규화된 Mel-spectrogram 추출"""
        try:
            audio, sr = librosa.load(
                file_path,
                sr=config.SAMPLE_RATE,
                duration=config.DURATION
            )

            target_length = config.SAMPLE_RATE * config.DURATION
            if len(audio) < target_length:
                audio = np.pad(audio, (0, target_length - len(audio)))
            else:
                audio = audio[:target_length]

            mel_spec = librosa.feature.melspectrogram(
                y=audio,
                sr=sr,
                n_mels=config.N_MELS,
                n_fft=config.N_FFT,
                hop_length=config.HOP_LENGTH
            )
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
            return self._normalize(mel_spec_db).astype(np.float32)

        except Exception as e:
            print(f"오류 발생 ({file_path}): {str(e)}")
            return None

    def _cache_key(self):
        """전처리 파라미터 기반 캐시 키 — config 변경 시 자동 무효화"""
        params = (
            config.SAMPLE_RATE, config.DURATION, config.N_MELS,
            config.N_FFT, config.HOP_LENGTH,
        )
        h = hashlib.md5(str(params).encode()).hexdigest()[:10]
        return os.path.join(config.CACHE_PATH, f'features_{h}.npz')

    def _extract_all(self):
        """전체 메타데이터에 대해 특징 추출 (캐시 미스 시)"""
        print("데이터 전처리 중...")
        features, labels, folds = [], [], []

        for idx, row in self.metadata.iterrows():
            file_path = os.path.join(self.audio_path, row['filename'])
            if not os.path.exists(file_path):
                continue

            mel_spec = self.extract_features(file_path)
            if mel_spec is not None:
                features.append(mel_spec)
                labels.append(row['category'])
                folds.append(row['fold'])

            if (idx + 1) % 200 == 0:
                print(f"처리 완료: {idx + 1}/{len(self.metadata)}")

        if not features:
            raise RuntimeError(
                f"오디오 파일을 찾지 못했습니다. AUDIO_PATH 확인: {self.audio_path}"
            )

        return np.asarray(features), np.asarray(labels), np.asarray(folds)

    def _load_or_build_features(self):
        """캐시 확인 → 있으면 로드, 없으면 추출 후 저장"""
        cache_file = self._cache_key()

        if config.USE_FEATURE_CACHE and os.path.exists(cache_file):
            print(f"캐시 로드: {cache_file}")
            data = np.load(cache_file, allow_pickle=True)
            return data['features'], data['labels'], data['folds']

        X, y, folds = self._extract_all()

        if config.USE_FEATURE_CACHE:
            os.makedirs(config.CACHE_PATH, exist_ok=True)
            np.savez_compressed(cache_file, features=X, labels=y, folds=folds)
            print(f"캐시 저장: {cache_file}")

        return X, y, folds

    def prepare_data(self, test_fold=None):
        """
        ESC-50 fold 컬럼 기반 train/test split.

        Args:
            test_fold: 테스트로 사용할 fold 번호 (1~5). None이면 config 사용.

        Returns:
            X_train, X_test, y_train, y_test
        """
        test_fold = test_fold or config.TEST_FOLD

        X, y, folds = self._load_or_build_features()
        y_encoded = self.label_encoder.fit_transform(y)

        train_mask = folds != test_fold
        test_mask = folds == test_fold

        X_train = X[train_mask][..., np.newaxis]
        X_test = X[test_mask][..., np.newaxis]
        y_train = y_encoded[train_mask]
        y_test = y_encoded[test_mask]

        print(f"\nTest fold: {test_fold}")
        print(f"학습 데이터 shape: {X_train.shape}")
        print(f"테스트 데이터 shape: {X_test.shape}")

        return X_train, X_test, y_train, y_test
