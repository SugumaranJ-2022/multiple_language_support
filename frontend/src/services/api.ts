import axios from 'axios';
import type {
  AppSettings,
  ExportScope,
  HistoryListResponse,
  HistorySession,
  LanguageInfo,
  ModelCatalogItem,
  ModelStatus,
  TextTranslationResponse,
  TranslationResponse,
  WhisperModelId,
} from '../types';

const api = axios.create({
  baseURL: '/api',
  timeout: 300000, // 5 min for large audio uploads on CPU
});

export async function fetchHealth() {
  const { data } = await api.get('/health');
  return data;
}

export async function fetchLanguages(): Promise<{
  auto_detect_enabled_by_default: boolean;
  output_language: string;
  languages: LanguageInfo[];
}> {
  const { data } = await api.get('/languages');
  return data;
}

export async function fetchModels(): Promise<{
  models: ModelCatalogItem[];
  current_model: string;
  cuda_available: boolean;
  cached_models: string[];
}> {
  const { data } = await api.get('/models');
  return data;
}

export async function fetchModelStatus(): Promise<ModelStatus> {
  const { data } = await api.get('/model/status');
  return data;
}

export async function recommendModel(params: {
  language?: string;
  profile?: string;
  duration_seconds?: number;
}): Promise<{
  recommended_model: WhisperModelId;
  beam_size: number;
  reason: string;
  cuda_available: boolean;
  available_ram_mb: number;
  cached_models: string[];
}> {
  const { data } = await api.get('/model/recommend', { params });
  return data;
}

export async function loadModel(
  model_name: WhisperModelId,
  preferred_device?: 'auto' | 'cpu' | 'cuda'
): Promise<ModelStatus> {
  const { data } = await api.post('/model/load', { model_name, preferred_device });
  return data;
}

export async function translateRecordedBlob(
  blob: Blob,
  filename = 'recording.webm',
  options?: { language_override?: string; save_to_history?: boolean; title?: string }
): Promise<TranslationResponse> {
  const form = new FormData();
  form.append('file', blob, filename);
  if (options?.language_override) form.append('language_override', options.language_override);
  if (options?.save_to_history !== undefined) {
    form.append('save_to_history', String(options.save_to_history));
  }
  if (options?.title) form.append('title', options.title);
  const { data } = await api.post('/translate', form);
  return data;
}

export async function uploadAndTranslateAudio(
  file: File,
  options?: {
    language_override?: string;
    save_to_history?: boolean;
    title?: string;
    performance_profile?: string;
    target_language?: string;
    auto_detect?: boolean;
  },
  onUploadProgress?: (pct: number) => void,
  signal?: AbortSignal
): Promise<TranslationResponse> {
  const form = new FormData();
  form.append('file', file);
  if (options?.language_override) form.append('language_override', options.language_override);
  if (options?.save_to_history !== undefined) {
    form.append('save_to_history', String(options.save_to_history));
  }
  if (options?.title) form.append('title', options.title);
  if (options?.performance_profile) form.append('performance_profile', options.performance_profile);
  if (options?.target_language) form.append('target_language', options.target_language);
  if (options?.auto_detect !== undefined) form.append('auto_detect', String(options.auto_detect));

  const { data } = await api.post('/upload', form, {
    signal,
    onUploadProgress: (evt) => {
      if (evt.total && onUploadProgress) {
        onUploadProgress(Math.round((evt.loaded * 100) / evt.total));
      }
    },
  });
  return data;
}

export async function fetchHistory(params?: {
  search?: string;
  language?: string;
  model?: string;
  limit?: number;
  offset?: number;
}): Promise<HistoryListResponse> {
  const { data } = await api.get('/history', { params });
  return data;
}

export async function saveHistorySession(payload: {
  title: string;
  source_type: 'microphone' | 'upload';
  detected_languages: string[];
  original_source_text?: string;
  edited_source_text?: string | null;
  original_english_text: string;
  edited_english_text?: string | null;
  audio_duration_seconds: number;
  processing_time_ms: number;
  model_name: string;
  model_device: string;
  processing_status?: string;
  segments?: unknown[];
}): Promise<HistorySession> {
  const { data } = await api.post('/history', payload);
  return data;
}

export async function updateHistorySession(
  id: string,
  payload: { title?: string; edited_source_text?: string; edited_english_text?: string }
): Promise<HistorySession> {
  const { data } = await api.patch(`/history/${id}`, payload);
  return data;
}

export async function deleteHistorySession(id: string): Promise<void> {
  await api.delete(`/history/${id}`);
}

export async function clearAllHistory(): Promise<void> {
  await api.delete('/history', { params: { confirm: true } });
}

export function getExportUrl(
  sessionId: string,
  format: 'txt' | 'json' | 'srt' | 'vtt' | 'pdf' | 'docx',
  scope: ExportScope = 'english'
): string {
  return `/api/export/${sessionId}?format=${format}&scope=${scope}`;
}

export async function translateLiveText(
  payload: {
    text: string;
    source_language: string;
    target_language?: string;
    is_final?: boolean;
    grammar_correction?: boolean;
    request_seq?: number;
    session_id?: string;
    utterance_id?: string;
    speaker?: 'A' | 'B' | 'auto';
  },
  signal?: AbortSignal
): Promise<TextTranslationResponse> {
  const { data } = await api.post('/translate/text', payload, { signal });
  return data;
}

export async function resetConversationSession(sessionId: string): Promise<void> {
  await api.post('/conversation/reset', null, { params: { session_id: sessionId } });
}

export async function fetchSettings(): Promise<AppSettings> {
  const { data } = await api.get('/settings');
  return data;
}

export async function updateSettings(payload: AppSettings): Promise<AppSettings> {
  const { data } = await api.put('/settings', payload);
  return data;
}

export async function processAudioV1(file: Blob, preferLowLatency = false) {
  const form = new FormData();
  form.append('file', file, 'audio.wav');
  form.append('prefer_low_latency', String(preferLowLatency));
  const { data } = await api.post('/v1/audio/process', form);
  return data;
}

export async function fetchModelsStatusV1() {
  const { data } = await api.get('/v1/models/status');
  return data;
}

export async function fetchMetricsV1() {
  const { data } = await api.get('/v1/metrics');
  return data;
}

export type ModuleEndpointKey = 'tiny' | 'base' | 'small' | 'auto-best';

export interface ModuleProcessResult {
  module: string;
  source_text: string;
  english_text: string;
  detected_language: string;
  language_probability: number | null;
  selected_model: string;
  translation_engine: string;
  target_language: string;
  output_language: string;
  bypassed_nllb: boolean;
  model_selection_reason: string;
  quality_score: number;
  quality_classification: string;
  lifecycle_steps: string[];
  processing_status: string;
  transcription_ms: number;
  translation_ms: number;
  total_duration_ms: number;
  correlation_id: string;
  model_comparison?: Array<{
    model: string;
    quality_score: number;
    classification: string;
    detected_language: string;
    transcription_ms: number;
    has_text: boolean;
  }>;
}

export async function processModuleAudio(
  moduleKey: ModuleEndpointKey,
  file: Blob,
  filename = 'recording.webm'
): Promise<ModuleProcessResult> {
  const form = new FormData();
  form.append('file', file, filename);
  const { data } = await api.post(`/v1/modules/${moduleKey}/process`, form);
  return data;
}
