# ============================================
# trainer.py - 모델 학습 관리
# ============================================

import tensorflow as tf
from tensorflow import keras
import config
import os


class Trainer:
    """모델 학습 클래스"""

    def __init__(self, model):
        """
        초기화

        Args:
            model: Keras 모델
        """
        self.model = model
        self.history = None

    def get_callbacks(self):
        """학습 콜백 생성"""
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            keras.callbacks.ModelCheckpoint(
                filepath=f'{config.MODEL_SAVE_PATH}/best_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        return callbacks

    def train(self, X_train, y_train, X_val, y_val,
              epochs=None, batch_size=None):
        """
        모델 학습

        Args:
            X_train: 학습 데이터
            y_train: 학습 레이블
            X_val: 검증 데이터
            y_val: 검증 레이블
            epochs: 에포크 수
            batch_size: 배치 크기

        Returns:
            학습 히스토리
        """
        epochs = epochs or config.EPOCHS
        batch_size = batch_size or config.BATCH_SIZE

        # 모델 저장 폴더 생성
        os.makedirs(config.MODEL_SAVE_PATH, exist_ok=True)

        # 학습
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=self.get_callbacks(),
            verbose=1
        )

        return self.history

    def evaluate(self, X_test, y_test):
        """
        모델 평가

        Args:
            X_test: 테스트 데이터
            y_test: 테스트 레이블

        Returns:
            test_loss, test_acc
        """
        test_loss, test_acc = self.model.evaluate(X_test, y_test, verbose=0)
        print(f"\n테스트 정확도: {test_acc:.4f}")
        print(f"테스트 손실: {test_loss:.4f}")
        return test_loss, test_acc