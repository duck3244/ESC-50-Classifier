<script setup lang="ts">
import { onMounted, ref } from 'vue'
import FileUpload from './components/FileUpload.vue'
import PredictionResult from './components/PredictionResult.vue'
import { ApiException, getHealth, predict, type HealthResponse, type PredictResponse } from './api/client'

const health = ref<HealthResponse | null>(null)
const file = ref<File | null>(null)
const audioUrl = ref<string | null>(null)
const result = ref<PredictResponse | null>(null)
const loading = ref(false)
const error = ref<string | null>(null)

onMounted(async () => {
  try {
    health.value = await getHealth()
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  }
})

function onSelect(f: File) {
  file.value = f
  if (audioUrl.value) URL.revokeObjectURL(audioUrl.value)
  audioUrl.value = URL.createObjectURL(f)
  result.value = null
  error.value = null
}

async function onPredict() {
  if (!file.value) return
  loading.value = true
  error.value = null
  try {
    result.value = await predict(file.value)
  } catch (e) {
    if (e instanceof ApiException) error.value = e.message
    else error.value = e instanceof Error ? e.message : String(e)
  } finally {
    loading.value = false
  }
}
</script>

<template>
  <div class="min-h-screen bg-slate-50 text-slate-800">
    <div class="max-w-2xl mx-auto p-6 space-y-6">
      <header>
        <h1 class="text-2xl font-bold">ESC-50 Classifier</h1>
        <p class="text-sm text-slate-500 mt-1">
          오디오 파일을 업로드하면 50개 환경 소리 클래스로 분류합니다.
        </p>
      </header>

      <section v-if="health" class="text-xs text-slate-500 flex gap-3">
        <span :class="health.model_loaded ? 'text-emerald-600' : 'text-amber-600'">
          ● {{ health.status }}
        </span>
        <span>device: {{ health.device }}</span>
        <span>classes: {{ health.classes_count }}</span>
      </section>

      <FileUpload @select="onSelect" />

      <div v-if="file" class="space-y-3">
        <div class="text-sm text-slate-600">
          선택된 파일: <span class="font-mono">{{ file.name }}</span>
          ({{ (file.size / 1024).toFixed(1) }} KB)
        </div>
        <audio v-if="audioUrl" :src="audioUrl" controls class="w-full" />
        <button
          class="px-4 py-2 rounded-lg bg-blue-600 text-white font-medium hover:bg-blue-700 disabled:opacity-50 disabled:cursor-not-allowed transition"
          :disabled="loading"
          @click="onPredict"
        >
          {{ loading ? '분석 중...' : '분류하기' }}
        </button>
      </div>

      <div
        v-if="error"
        class="rounded-lg border border-red-200 bg-red-50 text-red-700 p-3 text-sm"
      >
        {{ error }}
      </div>

      <section v-if="result" class="rounded-2xl border border-slate-200 bg-white p-5">
        <h2 class="font-semibold mb-3">예측 결과 (Top {{ result.top_k.length }})</h2>
        <PredictionResult :result="result" />
      </section>
    </div>
  </div>
</template>
