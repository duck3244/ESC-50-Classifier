<script setup lang="ts">
import type { PredictResponse } from '../api/client'

defineProps<{ result: PredictResponse }>()
</script>

<template>
  <div class="space-y-3">
    <div class="flex items-baseline gap-3 text-sm text-slate-500">
      <span>추론 {{ result.inference_ms.toFixed(1) }}ms</span>
      <span v-if="result.audio_seconds !== null">
        길이 {{ result.audio_seconds.toFixed(2) }}s
      </span>
      <span v-if="result.truncated" class="text-amber-600">
        ⚠ 5초 초과 — 앞부분만 사용
      </span>
    </div>

    <ol class="space-y-2">
      <li
        v-for="(p, i) in result.top_k"
        :key="p.label"
        class="flex items-center gap-3"
      >
        <span class="w-6 text-slate-400 tabular-nums text-right">{{ i + 1 }}</span>
        <span class="w-40 truncate font-medium">{{ p.label }}</span>
        <div class="flex-1 h-2 bg-slate-100 rounded-full overflow-hidden">
          <div
            class="h-full bg-blue-500 transition-all"
            :style="{ width: (p.confidence * 100).toFixed(1) + '%' }"
          />
        </div>
        <span class="w-16 tabular-nums text-right text-sm text-slate-600">
          {{ (p.confidence * 100).toFixed(1) }}%
        </span>
      </li>
    </ol>
  </div>
</template>
