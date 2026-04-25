# ============================================
# api/server.py - FastAPI 앱 (lifespan + 에러 핸들러)
# ============================================

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse

from api.inference import engine
from api.routes import router
from api.schemas import ErrorBody, ErrorResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    print('=' * 50)
    print('ESC-50 추론 서버 기동')
    print('=' * 50)
    engine.load()
    print(f'모델 로드 완료 | device={engine.device} | classes={len(engine.classes)}')
    yield
    print('서버 종료')


app = FastAPI(
    title='ESC-50 Classifier API',
    version='0.1.0',
    lifespan=lifespan,
)

app.include_router(router)


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """detail이 dict면 그대로, str이면 GENERIC code로 래핑."""
    if isinstance(exc.detail, dict) and 'code' in exc.detail:
        body = ErrorBody(**exc.detail)
    else:
        body = ErrorBody(code='GENERIC', message=str(exc.detail))
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(error=body).model_dump(),
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=ErrorResponse(
            error=ErrorBody(code='INTERNAL', message=str(exc))
        ).model_dump(),
    )
