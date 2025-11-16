# ============================================
# predictor.py - 예측 클래스
# ============================================

import numpy as np
from data_loader import DataLoader


class Predictor:
    """오디오 파일 예측 클래스"""

    def __init__(self, model, label_encoder):
        """
        초기화

        Args:
            model: 학습된 Keras 모델
            label_encoder: 레이블 인코더
        """
        self.model = model
        self.label_encoder = label_encoder
        self.data_loader = DataLoader()

    def predict(self, audio_file_path):
        """
        단일 오디오 파일 예측

        Args:
            audio_file_path: 오디오 파일 경로

        Returns:
            predicted_class, confidence
        """
        mel_spec = self.data_loader.extract_features(audio_file_path)

        if mel_spec is None:
            return None, None

        # 배치 및 채널 차원 추가
        mel_spec = mel_spec[np.newaxis, ..., np.newaxis]

        # 예측
        prediction = self.model.predict(mel_spec, verbose=0)
        predicted_class_idx = np.argmax(prediction)
        predicted_class = self.label_encoder.inverse_transform([predicted_class_idx])[0]
        confidence = np.max(prediction)

        return predicted_class, confidence

    def predict_batch(self, audio_file_paths):
        """
        여러 오디오 파일 배치 예측

        Args:
            audio_file_paths: 오디오 파일 경로 리스트

        Returns:
            predictions, confidences
        """
        results = []

        for path in audio_file_paths:
            pred_class, confidence = self.predict(path)
            results.append({
                'file': path,
                'predicted_class': pred_class,
                'confidence': confidence
            })

        return results