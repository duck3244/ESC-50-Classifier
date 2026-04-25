# ============================================
# model.py - CNN 모델 정의
# ============================================

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import config


@keras.utils.register_keras_serializable(package='esc50')
class SpecAugment(layers.Layer):
    """
    SpecAugment: 학습 시에만 mel-spectrogram에 frequency/time 마스킹 적용.
    Park et al., "SpecAugment" (2019).

    register_keras_serializable 데코레이터로 keras.models.load_model 시
    custom_objects 인자 없이 자동 인식되도록 등록.
    """

    def __init__(self, freq_mask_param, time_mask_param,
                 num_freq_masks=2, num_time_masks=2, **kwargs):
        super().__init__(**kwargs)
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.num_freq_masks = num_freq_masks
        self.num_time_masks = num_time_masks

    def _apply_mask(self, x, axis, mask_param, num_masks):
        # x shape: (batch, freq, time, channels)
        shape = tf.shape(x)
        dim = shape[axis]

        for _ in range(num_masks):
            f = tf.random.uniform([], 0, mask_param + 1, dtype=tf.int32)
            f = tf.minimum(f, dim)
            f0 = tf.random.uniform([], 0, dim - f + 1, dtype=tf.int32)

            # axis 위치에 길이 dim의 마스크 벡터 생성 후 broadcast
            indices = tf.range(dim)
            mask_1d = tf.logical_or(indices < f0, indices >= f0 + f)

            # broadcast shape: (1, ..., dim, ..., 1)
            broadcast_shape = [1, 1, 1, 1]
            broadcast_shape[axis] = -1
            mask = tf.reshape(mask_1d, broadcast_shape)
            x = tf.where(mask, x, tf.zeros_like(x))

        return x

    def call(self, inputs, training=None):
        if not training:
            return inputs

        x = self._apply_mask(inputs, axis=1, mask_param=self.freq_mask_param,
                             num_masks=self.num_freq_masks)
        x = self._apply_mask(x, axis=2, mask_param=self.time_mask_param,
                             num_masks=self.num_time_masks)
        return x

    def get_config(self):
        cfg = super().get_config()
        cfg.update({
            'freq_mask_param': self.freq_mask_param,
            'time_mask_param': self.time_mask_param,
            'num_freq_masks': self.num_freq_masks,
            'num_time_masks': self.num_time_masks,
        })
        return cfg


class ESC50Model:
    """ESC-50 분류를 위한 CNN 모델"""

    def __init__(self):
        self.model = None

    def build(self, input_shape, num_classes):
        """
        CNN 모델 생성. SpecAugment(옵션) → 4 Conv blocks → GAP → Dense.
        """
        inputs = keras.Input(shape=input_shape)
        x = inputs

        if config.USE_SPEC_AUGMENT:
            x = SpecAugment(
                freq_mask_param=config.FREQ_MASK_PARAM,
                time_mask_param=config.TIME_MASK_PARAM,
                num_freq_masks=config.NUM_FREQ_MASKS,
                num_time_masks=config.NUM_TIME_MASKS,
                name='spec_augment',
            )(x)

        for filters in (32, 64, 128, 256):
            x = layers.Conv2D(filters, (3, 3), padding='same', activation='relu')(x)
            x = layers.BatchNormalization()(x)
            x = layers.MaxPooling2D((2, 2))(x)
            x = layers.Dropout(0.25)(x)

        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        outputs = layers.Dense(num_classes, activation='softmax')(x)

        self.model = keras.Model(inputs, outputs, name='esc50_cnn')
        return self.model

    def compile(self, learning_rate=None):
        learning_rate = learning_rate or config.LEARNING_RATE
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

    def summary(self):
        return self.model.summary()

    def get_model(self):
        return self.model
