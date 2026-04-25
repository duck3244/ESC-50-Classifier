# ============================================
# api/routes.py - HTTP 엔드포인트
# ============================================

import os
import tempfile

from fastapi import APIRouter, File, HTTPException, UploadFile, status

from api.inference import engine
from api.schemas import (
    ClassesResponse,
    HealthResponse,
    PredictResponse,
)
from api.settings import settings

router = APIRouter(prefix='/api')


@router.get('/health', response_model=HealthResponse)
def health():
    return HealthResponse(
        status='ok' if engine.model is not None else 'loading',
        model_loaded=engine.model is not None,
        classes_count=len(engine.classes),
        device=engine.device,
    )


@router.get('/classes', response_model=ClassesResponse)
def classes():
    if engine.model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={'code': 'MODEL_NOT_READY', 'message': '모델 로드 중'},
        )
    return ClassesResponse(classes=list(map(str, engine.classes)),
                           count=len(engine.classes))


@router.post('/predict', response_model=PredictResponse)
async def predict(file: UploadFile = File(...)):
    if engine.model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={'code': 'MODEL_NOT_READY', 'message': '모델 로드 중'},
        )

    data = await file.read()
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail={
                'code': 'FILE_TOO_LARGE',
                'message': f'최대 {settings.max_upload_bytes} bytes',
            },
        )
    if not data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={'code': 'EMPTY_FILE', 'message': '빈 파일'},
        )

    # 사용자 파일명을 디스크에 쓰지 않음 (path traversal 방지) — tempfile 자동 명명
    suffix = os.path.splitext(file.filename or '')[1] or '.wav'
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name

    try:
        result = engine.predict(tmp_path)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={'code': 'AUDIO_DECODE_FAILED', 'message': str(e)},
        )
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass

    return PredictResponse(**result)
