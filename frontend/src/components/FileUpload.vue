<script setup lang="ts">
import { ref } from 'vue'

const emit = defineEmits<{ (e: 'select', file: File): void }>()
const dragOver = ref(false)
const inputRef = ref<HTMLInputElement | null>(null)

function onChange(e: Event) {
  const f = (e.target as HTMLInputElement).files?.[0]
  if (f) emit('select', f)
}

function onDrop(e: DragEvent) {
  dragOver.value = false
  const f = e.dataTransfer?.files?.[0]
  if (f) emit('select', f)
}
</script>

<template>
  <label
    class="flex flex-col items-center justify-center w-full h-40 rounded-2xl border-2 border-dashed cursor-pointer transition"
    :class="dragOver ? 'border-blue-500 bg-blue-50' : 'border-slate-300 hover:bg-slate-50'"
    @dragover.prevent="dragOver = true"
    @dragleave.prevent="dragOver = false"
    @drop.prevent="onDrop"
  >
    <span class="text-slate-500">오디오 파일을 끌어놓거나 클릭해서 선택</span>
    <span class="text-xs text-slate-400 mt-1">WAV / MP3 / FLAC · 5초 권장</span>
    <input
      ref="inputRef"
      type="file"
      accept="audio/*"
      class="hidden"
      @change="onChange"
    />
  </label>
</template>
