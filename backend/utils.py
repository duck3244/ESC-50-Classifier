# ============================================
# utils.py - 유틸리티 함수
# ============================================

import matplotlib.pyplot as plt
import numpy as np
import os
import random
import tensorflow as tf
from tensorflow import keras
import config


def set_seeds(seed=None):
    """전역 시드 고정 — numpy, random, tensorflow, PYTHONHASHSEED"""
    seed = seed if seed is not None else config.RANDOM_STATE
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    print(f"시드 고정: {seed}")


def plot_training_history(history, save_path='training_history.png'):
    """
    학습 히스토리 시각화

    Args:
        history: 학습 히스토리
        save_path: 저장 경로
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # 정확도
    axes[0].plot(history.history['accuracy'], label='Train')
    axes[0].plot(history.history['val_accuracy'], label='Validation')
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)

    # 손실
    axes[1].plot(history.history['loss'], label='Train')
    axes[1].plot(history.history['val_loss'], label='Validation')
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"학습 히스토리가 {save_path}에 저장되었습니다.")
    plt.show()


def save_model(model, filename=None):
    """
    모델 저장

    Args:
        model: Keras 모델
        filename: 저장 파일명
    """
    filename = filename or config.MODEL_NAME
    filepath = os.path.join(config.MODEL_SAVE_PATH, filename)

    os.makedirs(config.MODEL_SAVE_PATH, exist_ok=True)
    model.save(filepath)
    print(f"모델이 {filepath}에 저장되었습니다.")


def load_model(filename=None):
    """
    모델 로드. SpecAugment 등 커스텀 레이어 의존성을 자동 등록.

    Args:
        filename: 로드할 파일명

    Returns:
        Keras 모델
    """
    # 커스텀 레이어 등록 보장 (model 모듈 import 시 register_keras_serializable 발동)
    import model as _model_module  # noqa: F401

    filename = filename or config.MODEL_NAME
    filepath = os.path.join(config.MODEL_SAVE_PATH, filename)

    loaded = keras.models.load_model(filepath)
    print(f"모델이 {filepath}에서 로드되었습니다.")
    return loaded


def load_label_classes(filename='label_classes.npy'):
    """학습 시 저장된 클래스명 배열 로드 (영어 50종)."""
    filepath = os.path.join(config.MODEL_SAVE_PATH, filename)
    return np.load(filepath, allow_pickle=True)


def save_label_classes(label_encoder, filename='label_classes.npy'):
    """학습 후 LabelEncoder.classes_를 디스크에 영속화."""
    filepath = os.path.join(config.MODEL_SAVE_PATH, filename)
    os.makedirs(config.MODEL_SAVE_PATH, exist_ok=True)
    np.save(filepath, label_encoder.classes_)
    print(f"클래스 라벨이 {filepath}에 저장되었습니다.")