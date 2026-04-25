# ============================================
# api/settings.py - API 서버 환경변수 기반 설정
# ============================================

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

import config as train_config


class APISettings(BaseSettings):
    """
    환경변수 기반 API 서버 설정. 학습용 config.py와 분리.
    .env 파일 또는 ESC50_* 환경변수로 오버라이드 가능.
    """

    model_config = SettingsConfigDict(
        env_file='.env',
        env_prefix='ESC50_',
        extra='ignore',
    )

    host: str = '127.0.0.1'
    port: int = 8001  # 8000은 사용자 다른 프로세스가 점유 중

    # 모델/라벨 파일명 (backend/models/ 기준)
    model_filename: str = 'best_model.h5'
    label_filename: str = 'label_classes.npy'

    # 추론은 CPU로 강제 — GPU는 학습용으로 남김. 필요 시 false로.
    force_cpu: bool = True

    # 시작 시 더미 입력으로 그래프 빌드해 첫 요청 지연 제거
    warmup_on_startup: bool = True

    # 업로드 제한
    max_upload_bytes: int = 10 * 1024 * 1024  # 10 MB
    allowed_audio_mimes: tuple = (
        'audio/wav', 'audio/x-wav', 'audio/wave',
        'audio/mpeg', 'audio/mp3',
        'audio/flac', 'audio/ogg', 'audio/webm',
    )

    # 응답 Top-K
    top_k: int = 5

    @property
    def model_path(self) -> Path:
        return Path(train_config.MODEL_SAVE_PATH) / self.model_filename

    @property
    def label_path(self) -> Path:
        return Path(train_config.MODEL_SAVE_PATH) / self.label_filename


settings = APISettings()
