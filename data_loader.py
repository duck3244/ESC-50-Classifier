# ============================================
# data_loader.py - 데이터 로딩 및 전처리
# ============================================

import os
import numpy as np
import pandas as pd
import librosa
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import config


class DataLoader:
    """ESC-50 데이터셋 로더 및 전처리"""

    def __init__(self, data_path=None):
        """
        초기화

        Args:
            data_path: 데이터셋 경로 (None이면 config 사용)
        """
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
        print(f"\n클래스 분포:\n{self.metadata['category'].value_counts()}")
        return self.metadata

    def extract_features(self, file_path):
        """
        오디오 파일에서 Mel-spectrogram 특징 추출

        Args:
            file_path: 오디오 파일 경로

        Returns:
            Mel-spectrogram 특징
        """
        try:
            # 오디오 로드
            audio, sr = librosa.load(
                file_path,
                sr=config.SAMPLE_RATE,
                duration=config.DURATION
            )

            # 길이 정규화
            target_length = config.SAMPLE_RATE * config.DURATION
            if len(audio) < target_length:
                audio = np.pad(audio, (0, target_length - len(audio)))
            else:
                audio = audio[:target_length]

            # Mel-spectrogram 생성
            mel_spec = librosa.feature.melspectrogram(
                y=audio,
                sr=sr,
                n_mels=config.N_MELS,
                n_fft=config.N_FFT,
                hop_length=config.HOP_LENGTH
            )

            # 로그 스케일 변환
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

            return mel_spec_db

        except Exception as e:
            print(f"오류 발생 ({file_path}): {str(e)}")
            return None

    def prepare_data(self, test_size=None, random_state=None):
        """
        데이터 준비 및 전처리

        Args:
            test_size: 테스트 데이터 비율
            random_state: 랜덤 시드

        Returns:
            X_train, X_test, y_train, y_test
        """
        test_size = test_size or config.TEST_SIZE
        random_state = random_state or config.RANDOM_STATE

        print("데이터 전처리 중...")

        features = []
        labels = []

        for idx, row in self.metadata.iterrows():
            file_path = os.path.join(self.audio_path, row['filename'])

            if not os.path.exists(file_path):
                continue

            mel_spec = self.extract_features(file_path)

            if mel_spec is not None:
                features.append(mel_spec)
                labels.append(row['category'])

            if (idx + 1) % 100 == 0:
                print(f"처리 완료: {idx + 1}/{len(self.metadata)}")

        # NumPy 배열로 변환
        X = np.array(features)
        y = np.array(labels)

        # 레이블 인코딩
        y_encoded = self.label_encoder.fit_transform(y)

        # 데이터 분할
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded,
            test_size=test_size,
            random_state=random_state,
            stratify=y_encoded
        )

        # 채널 차원 추가 (CNN을 위해)
        X_train = X_train[..., np.newaxis]
        X_test = X_test[..., np.newaxis]

        print(f"\n학습 데이터 shape: {X_train.shape}")
        print(f"테스트 데이터 shape: {X_test.shape}")

        return X_train, X_test, y_train, y_test