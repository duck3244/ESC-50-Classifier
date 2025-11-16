# ============================================
# model.py - CNN 모델 정의
# ============================================

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import config


class ESC50Model:
    """ESC-50 분류를 위한 CNN 모델"""

    def __init__(self):
        self.model = None

    def build(self, input_shape, num_classes):
        """
        CNN 모델 생성

        Args:
            input_shape: 입력 데이터 shape
            num_classes: 클래스 수

        Returns:
            Keras 모델
        """
        model = keras.Sequential([
            # Convolution Block 1
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Convolution Block 2
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Convolution Block 3
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Convolution Block 4
            layers.Conv2D(256, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Flatten and Dense layers
            layers.Flatten(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),

            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),

            # Output layer
            layers.Dense(num_classes, activation='softmax')
        ])

        self.model = model
        return model

    def compile(self, learning_rate=None):
        """
        모델 컴파일

        Args:
            learning_rate: 학습률
        """
        learning_rate = learning_rate or config.LEARNING_RATE

        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

    def summary(self):
        """모델 구조 출력"""
        return self.model.summary()

    def get_model(self):
        """모델 반환"""
        return self.model