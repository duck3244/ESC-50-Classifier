// 백엔드 API 호출 래퍼. Vite proxy를 통해 /api로 라우팅됨.

export interface Prediction {
  label: string
  confidence: number
}

export interface PredictResponse {
  top_k: Prediction[]
  inference_ms: number
  audio_seconds: number | null
  truncated: boolean
}

export interface HealthResponse {
  status: string
  model_loaded: boolean
  classes_count: number
  device: string
}

export interface ApiError {
  code: string
  message: string
}

class ApiException extends Error {
  constructor(public readonly error: ApiError, public readonly status: number) {
    super(`[${error.code}] ${error.message}`)
  }
}

async function parse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let body: { error?: ApiError } = {}
    try { body = await res.json() } catch { /* ignore */ }
    throw new ApiException(
      body.error ?? { code: 'NETWORK', message: res.statusText || 'request failed' },
      res.status,
    )
  }
  return res.json() as Promise<T>
}

export async function getHealth(): Promise<HealthResponse> {
  return parse(await fetch('/api/health'))
}

export async function getClasses(): Promise<{ classes: string[]; count: number }> {
  return parse(await fetch('/api/classes'))
}

export async function predict(file: File): Promise<PredictResponse> {
  const fd = new FormData()
  fd.append('file', file)
  return parse(await fetch('/api/predict', { method: 'POST', body: fd }))
}

export { ApiException }
