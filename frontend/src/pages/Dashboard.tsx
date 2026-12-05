import { useEffect, useState } from 'react';
import { Columns, FileText, Globe } from 'lucide-react';
import { AudioRecorder } from '../components/AudioRecorder';
import { LanguageDisplay } from '../components/LanguageDisplay';
import { ModelStatus } from '../components/ModelStatus';
import { TranscriptionPanel } from '../components/TranscriptionPanel';
import { TranslationOutput } from '../components/TranslationOutput';
import { useWebSocketTranslation } from '../hooks/useWebSocket';
import {
  fetchModelStatus,
  fetchSettings,
  saveHistorySession,
  translateRecordedBlob,
} from '../services/api';
import type { AppSettings, DisplayMode, ModelStatus as ModelStatusType, RecordingState } from '../types';

export function Dashboard() {
  const [recordingState, setRecordingState] = useState<RecordingState>('idle');
  const [displayMode, setDisplayMode] = useState<DisplayMode>('both');
  const [modelStatus, setModelStatus] = useState<ModelStatusType | null>(null);
  const [appSettings, setAppSettings] = useState<AppSettings | null>(null);
  const [editedSourceText, setEditedSourceText] = useState<string | null>(null);
  const [editedText, setEditedText] = useState<string | null>(null);
  const [fallbackFinalText, setFallbackFinalText] = useState('');
  const [fallbackDetectedLangs, setFallbackDetectedLangs] = useState<string[]>([]);
  const [isSaving, setIsSaving] = useState(false);
  const [savedId, setSavedId] = useState<string | null>(null);
  const [bannerError, setBannerError] = useState<string | null>(null);

  const ws = useWebSocketTranslation();

  useEffect(() => {
    fetchModelStatus().then(setModelStatus).catch(() => {});
    fetchSettings().then(setAppSettings).catch(() => {});
  }, []);

  const combinedOriginalText = ws.wsState.finalOriginalText;
  const combinedFinalText = ws.wsState.finalText || fallbackFinalText;
  const combinedDetectedLangs =
    ws.wsState.detectedLanguages.length > 0 ? ws.wsState.detectedLanguages : fallbackDetectedLangs;

  const handleStartStream = async () => {
    setBannerError(null);
    setSavedId(null);
    setEditedSourceText(null);
    setEditedText(null);
    setFallbackFinalText('');
    setFallbackDetectedLangs([]);
    return ws.connectAndStart({
      language_override: appSettings?.auto_language_detection ? 'auto' : appSettings?.language_override,
      grammar_correction: appSettings?.grammar_correction,
      vad_enabled: appSettings?.vad_enabled,
      vad_threshold: appSettings?.vad_threshold,
      silence_duration_ms: appSettings?.silence_duration_ms,
      window_seconds: appSettings?.stream_window_seconds,
      overlap_seconds: appSettings?.stream_overlap_seconds,
      enable_fallback: appSettings?.enable_fallback_translation,
    });
  };

  const handleStopStream = async (fallbackBlob: Blob | null) => {
    if (ws.wsState.connected) {
      const completed = await ws.stopAndAwaitCompletion();
      ws.disconnect();
      if (appSettings?.save_history && (completed.finalText.trim() || completed.originalText.trim())) {
        try {
          const saved = await saveHistorySession({
            title: `Voice Session ${new Date().toLocaleString()}`,
            source_type: 'microphone',
            detected_languages: completed.detectedLanguages,
            original_source_text: completed.originalText,
            original_english_text: completed.finalText,
            audio_duration_seconds: 0,
            processing_time_ms: 0,
            model_name: modelStatus?.model_name || 'small',
            model_device: modelStatus?.device || 'cpu',
            segments: ws.wsState.segments,
          });
          setSavedId(saved.id);
        } catch {
          // Non-fatal auto-save error
        }
      }
    } else if (fallbackBlob && fallbackBlob.size > 0) {
      try {
        const res = await translateRecordedBlob(fallbackBlob, 'recording.webm', {
          language_override: appSettings?.auto_language_detection ? undefined : appSettings?.language_override,
          save_to_history: appSettings?.save_history,
        });
        setFallbackFinalText(res.english_text);
        setFallbackDetectedLangs(res.language_metadata.detected_languages);
        if (res.session_id) setSavedId(res.session_id);
      } catch {
        setBannerError('Unable to translate the recorded audio. Please verify the backend is running.');
      }
    }
    fetchModelStatus().then(setModelStatus).catch(() => {});
  };

  const handleCancelStream = () => {
    if (ws.wsState.connected) {
      ws.sendControl('cancel');
      ws.disconnect();
    }
    ws.resetTranscript();
    setFallbackFinalText('');
    setFallbackDetectedLangs([]);
    setEditedSourceText(null);
    setEditedText(null);
  };

  const handleSave = async () => {
    const englishToSave = editedText !== null ? editedText : combinedFinalText;
    const sourceToSave = editedSourceText !== null ? editedSourceText : combinedOriginalText;
    if (!englishToSave.trim() && !sourceToSave.trim()) return;
    setIsSaving(true);
    try {
      const saved = await saveHistorySession({
        title: `Voice Session ${new Date().toLocaleString()}`,
        source_type: 'microphone',
        detected_languages: combinedDetectedLangs,
        original_source_text: combinedOriginalText || sourceToSave,
        edited_source_text:
          editedSourceText !== null && editedSourceText !== combinedOriginalText ? editedSourceText : null,
        original_english_text: combinedFinalText || englishToSave,
        edited_english_text:
          editedText !== null && editedText !== combinedFinalText ? editedText : null,
        audio_duration_seconds: 0,
        processing_time_ms: 0,
        model_name: modelStatus?.model_name || 'small',
        model_device: modelStatus?.device || 'cpu',
        segments: ws.wsState.segments,
      });
      setSavedId(saved.id);
    } catch {
      setBannerError('Failed to save session to local history.');
    } finally {
      setIsSaving(false);
    }
  };

  const handleClear = () => {
    ws.resetTranscript();
    setFallbackFinalText('');
    setFallbackDetectedLangs([]);
    setEditedSourceText(null);
    setEditedText(null);
    setSavedId(null);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
            LinguaVoice AI Dashboard
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Speak naturally in English, Tamil, Telugu, Malayalam, Hindi, or switch languages mid-sentence.
          </p>
        </div>
        <ModelStatus status={modelStatus} />
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3">
        <LanguageDisplay
          detectedLanguages={combinedDetectedLangs}
          autoDetectEnabled={appSettings?.auto_language_detection ?? true}
          languageOverride={appSettings?.language_override ?? 'auto'}
        />

        <div
          className="inline-flex rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 p-1 text-xs"
          role="group"
          aria-label="Display Mode"
        >
          <button
            type="button"
            onClick={() => setDisplayMode('transcription')}
            className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 font-medium transition-colors ${
              displayMode === 'transcription'
                ? 'bg-indigo-600 text-white'
                : 'text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-700'
            }`}
          >
            <FileText className="w-3.5 h-3.5" /> Transcription Only
          </button>
          <button
            type="button"
            onClick={() => setDisplayMode('translation')}
            className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 font-medium transition-colors ${
              displayMode === 'translation'
                ? 'bg-indigo-600 text-white'
                : 'text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-700'
            }`}
          >
            <Globe className="w-3.5 h-3.5" /> Translation Only
          </button>
          <button
            type="button"
            onClick={() => setDisplayMode('both')}
            className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 font-medium transition-colors ${
              displayMode === 'both'
                ? 'bg-indigo-600 text-white'
                : 'text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-700'
            }`}
          >
            <Columns className="w-3.5 h-3.5" /> Dual Panel
          </button>
        </div>
      </div>

      {(bannerError || ws.wsState.error) && (
        <div
          role="alert"
          className="rounded-xl border border-red-300 dark:border-red-800 bg-red-50 dark:bg-red-950/40 px-4 py-3 text-sm text-red-700 dark:text-red-300"
        >
          {bannerError || ws.wsState.error}
        </div>
      )}

      <AudioRecorder
        recordingState={recordingState}
        onStateChange={setRecordingState}
        noiseSuppression={appSettings?.noise_suppression ?? true}
        echoCancellation={appSettings?.echo_cancellation ?? true}
        micSensitivity={appSettings?.mic_sensitivity ?? 1.0}
        wsConnected={ws.wsState.connected}
        processingStatus={ws.wsState.processingStatus}
        queuedSeconds={ws.wsState.queuedSeconds}
        onStartStream={handleStartStream}
        onPcmFrame={ws.sendPcmFrame}
        onPauseStream={() => ws.sendControl('pause')}
        onResumeStream={() => ws.sendControl('resume')}
        onStopStream={handleStopStream}
        onCancelStream={handleCancelStream}
      />

      <div
        className={`grid gap-4 ${
          displayMode === 'both' ? 'grid-cols-1 lg:grid-cols-2' : 'grid-cols-1'
        }`}
      >
        {(displayMode === 'both' || displayMode === 'transcription') && (
          <TranscriptionPanel
            finalText={combinedOriginalText}
            partialText={ws.wsState.partialOriginalText}
            editedText={editedSourceText}
            onEditText={setEditedSourceText}
            onClear={handleClear}
            detectedLanguages={combinedDetectedLangs}
            isLive={recordingState === 'recording'}
          />
        )}

        {(displayMode === 'both' || displayMode === 'translation') && (
          <TranslationOutput
            finalText={combinedFinalText}
            partialText={ws.wsState.partialText}
            editedText={editedText}
            onEditText={setEditedText}
            onSaveSession={handleSave}
            onClear={handleClear}
            segments={ws.wsState.segments}
            isSaving={isSaving}
            savedId={savedId}
            translationStatus={ws.wsState.translationStatus}
          />
        )}
      </div>
    </div>
  );
}
