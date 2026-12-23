export type RecordingState =
  | 'idle'
  | 'requesting_permission'
  | 'model_loading'
  | 'connecting'
  | 'recording'
  | 'paused'
  | 'processing'
  | 'finalizing'
  | 'completed'
  | 'cancelled'
  | 'error';

export type WhisperModelId = 'tiny' | 'base' | 'small' | 'medium' | 'large-v3';
export type ThemeMode = 'light' | 'dark' | 'system';
export type DisplayMode = 'both' | 'transcription' | 'translation';
export type ExportScope = 'english' | 'source' | 'both';
export type RecognitionMode = 'offline' | 'online_browser';
export type ConversationLang = 'en' | 'ta' | 'te' | 'ml' | 'kn' | 'hi';
export type SpeakerRole = 'A' | 'B' | 'auto';
export type PerformanceProfile = 'auto' | 'ultra_fast' | 'fast' | 'balanced' | 'accuracy';

export interface ConversationTurnItem {
  utterance_id: string;
  speaker: 'A' | 'B';
  source_lang: string;
  target_lang: ConversationLang;
  original_text: string;
  translated_text: string;
  is_final: boolean;
  confidence_label: 'high' | 'medium' | 'low';
  quality_issues?: string[];
  processing_time_ms?: number;
  translator_engine?: string;
  timestamp: string;
}

export interface LatencyMetrics {
  firstInterimMs: number | null;
  sttMs: number | null;
  translationMs: number | null;
  endToEndMs: number | null;
}

export interface TextTranslationResponse {
  original_text: string;
  english_text: string;
  translated_text: string;
  detected_language: string;
  target_language: ConversationLang;
  validation_status: string;
  confidence_label: 'high' | 'medium' | 'low';
  quality_issues: string[];
  is_final: boolean;
  processing_time_ms: number;
  translator_engine: string;
  request_seq: number | null;
  utterance_id?: string | null;
  speaker?: string;
}

export interface LanguageInfo {
  code: string;
  name: string;
  native_name: string;
  input_supported: boolean;
  output_supported: boolean;
}

export interface ModelCatalogItem {
  id: WhisperModelId;
  name: string;
  mode: string;
  purpose: string;
  approx_size_mb: number;
  recommended_ram_gb: number;
}

export interface ModelStatus {
  model_name: string;
  state: 'unloaded' | 'loading' | 'ready' | 'error';
  device: string;
  compute_type: string;
  cuda_available: boolean;
  cpu_threads: number;
  offline_mode: boolean;
  load_time_ms: number | null;
  error_message: string | null;
  cached_models: string[];
  engine?: string;
  profile?: string;
  active_model_size_mb?: number | null;
}

export interface Segment {
  segment_index: number;
  start_time: number;
  end_time: number;
  detected_language: string;
  language_probability: number | null;
  original_text?: string;
  english_text: string;
  is_final: boolean;
  validation_status: string;
  user_notice?: string | null;
}

export interface LanguageMetadata {
  primary_language: string;
  primary_language_name: string;
  detected_languages: string[];
  is_mixed_language: boolean;
  confidence: number | null;
  low_confidence: boolean;
}

export interface TranslationResponse {
  session_id: string | null;
  english_text: string;
  output_language: 'en';
  segments: Segment[];
  language_metadata: LanguageMetadata;
  audio_duration_seconds: number;
  processing_time_ms: number;
  model_name: string;
  model_device: string;
  word_count: number;
  character_count: number;
  status: string;
  saved_to_history: boolean;
}

export interface HistorySession {
  id: string;
  title: string;
  source_type: string;
  detected_languages: string[];
  original_source_text: string;
  edited_source_text: string | null;
  original_english_text: string;
  edited_english_text: string | null;
  output_language: string;
  audio_duration_seconds: number;
  processing_time_ms: number;
  model_name: string;
  model_device: string;
  processing_status: string;
  created_at: string;
  updated_at: string;
  segments: Segment[];
}

export interface HistoryListResponse {
  items: HistorySession[];
  total: number;
  limit: number;
  offset: number;
}

export type ModelPreset = 'fast' | 'balanced' | 'high_accuracy' | 'maximum_accuracy';

export interface AppSettings {
  selected_model: WhisperModelId;
  model_preset: ModelPreset;
  preferred_device: 'auto' | 'cpu' | 'cuda';
  auto_language_detection: boolean;
  language_override: 'auto' | 'en' | 'ta' | 'te' | 'ml' | 'hi';
  mic_sensitivity: number;
  noise_suppression: boolean;
  echo_cancellation: boolean;
  grammar_correction: boolean;
  vad_enabled: boolean;
  vad_threshold: number;
  silence_duration_ms: number;
  enable_fallback_translation: boolean;
  stream_window_seconds: number;
  stream_overlap_seconds: number;
  save_history: boolean;
  save_audio: boolean;
  theme: ThemeMode;
}
