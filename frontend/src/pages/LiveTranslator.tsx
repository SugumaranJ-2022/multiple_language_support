import { useEffect, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Columns,
  FileText,
  Globe,
  ShieldCheck,
  Wifi,
  WifiOff,
  Zap,
} from 'lucide-react';
import { AudioRecorder } from '../components/AudioRecorder';
import { LanguageDisplay } from '../components/LanguageDisplay';
import { ModelStatus } from '../components/ModelStatus';
import { TranscriptionPanel } from '../components/TranscriptionPanel';
import { TranslationOutput } from '../components/TranslationOutput';
import { BROWSER_SOURCE_LANGUAGES, useBrowserSpeech } from '../hooks/useBrowserSpeech';
import { useWebSocketTranslation } from '../hooks/useWebSocket';
import {
  fetchModelStatus,
  fetchSettings,
  saveHistorySession,
  translateRecordedBlob,
} from '../services/api';
import type {
  AppSettings,
  DisplayMode,
  LatencyMetrics,
  ModelStatus as ModelStatusType,
  RecognitionMode,
  RecordingState,
  Segment,
} from '../types';

export function LiveTranslator() {
  const [recordingState, setRecordingState] = useState<RecordingState>('idle');
  const [displayMode, setDisplayMode] = useState<DisplayMode>('both');
  const [recognitionMode, setRecognitionMode] = useState<RecognitionMode>('offline');
  const [onlineConsentAccepted, setOnlineConsentAccepted] = useState(false);
  const [showPrivacyModal, setShowPrivacyModal] = useState(false);
  const [onlineSourceLang, setOnlineSourceLang] = useState('ta-IN');
  const [targetLanguage, setTargetLanguage] = useState<'en'>('en');
  const [isNetworkOnline, setIsNetworkOnline] = useState<boolean>(
    typeof navigator !== 'undefined' ? navigator.onLine : true
  );

  const [modelStatus, setModelStatus] = useState<ModelStatusType | null>(null);
  const [appSettings, setAppSettings] = useState<AppSettings | null>(null);
  const [editedSourceText, setEditedSourceText] = useState<string | null>(null);
  const [editedText, setEditedText] = useState<string | null>(null);
  const [fallbackFinalText, setFallbackFinalText] = useState('');
  const [fallbackDetectedLangs, setFallbackDetectedLangs] = useState<string[]>([]);
  const [preservedOrigText, setPreservedOrigText] = useState('');
  const [preservedFinalText, setPreservedFinalText] = useState('');
  const [preservedSegments, setPreservedSegments] = useState<Segment[]>([]);
  const [preservedLangs, setPreservedLangs] = useState<string[]>([]);

  const [isSaving, setIsSaving] = useState(false);
  const [savedId, setSavedId] = useState<string | null>(null);
  const [bannerError, setBannerError] = useState<string | null>(null);

  const [offlineMetrics, setOfflineMetrics] = useState<LatencyMetrics>({
    firstInterimMs: null,
    sttMs: null,
    translationMs: null,
    endToEndMs: null,
  });
  const offlineStartTsRef = useRef<number>(0);

  const ws = useWebSocketTranslation();
  const browserSpeech = useBrowserSpeech({
    sourceLanguage: onlineSourceLang,
    grammarCorrection: appSettings?.grammar_correction ?? false,
  });

  useEffect(() => {
    fetchModelStatus().then(setModelStatus).catch(() => {});
    fetchSettings().then(setAppSettings).catch(() => {});
  }, []);

  useEffect(() => {
    const onOnline = () => setIsNetworkOnline(true);
    const onOffline = () => setIsNetworkOnline(false);
    window.addEventListener('online', onOnline);
    window.addEventListener('offline', onOffline);
    return () => {
      window.removeEventListener('online', onOnline);
      window.removeEventListener('offline', onOffline);
    };
  }, []);

  // Track offline latency metrics from WebSocket updates
  useEffect(() => {
    if (recognitionMode !== 'offline' || offlineStartTsRef.current <= 0) return;
    if (
      (ws.wsState.partialOriginalText || ws.wsState.finalOriginalText) &&
      offlineMetrics.firstInterimMs === null
    ) {
      const elapsed = Math.round(performance.now() - offlineStartTsRef.current);
      setOfflineMetrics((prev) => ({ ...prev, firstInterimMs: elapsed }));
    }
  }, [
    recognitionMode,
    ws.wsState.partialOriginalText,
    ws.wsState.finalOriginalText,
    offlineMetrics.firstInterimMs,
  ]);

  useEffect(() => {
    if (recognitionMode !== 'offline' || offlineStartTsRef.current <= 0) return;
    if (ws.wsState.finalText) {
      const elapsed = Math.round(performance.now() - offlineStartTsRef.current);
      setOfflineMetrics((prev) => ({ ...prev, endToEndMs: elapsed }));
    }
  }, [recognitionMode, ws.wsState.finalText]);

  const activeOrig =
    recognitionMode === 'online_browser'
      ? browserSpeech.browserState.finalOriginalText
      : ws.wsState.finalOriginalText;
  const activePartialOrig =
    recognitionMode === 'online_browser'
      ? browserSpeech.browserState.partialOriginalText
      : ws.wsState.partialOriginalText;
  const activeFinal =
    recognitionMode === 'online_browser'
      ? browserSpeech.browserState.finalText
      : ws.wsState.finalText || fallbackFinalText;
  const activePartial =
    recognitionMode === 'online_browser'
      ? browserSpeech.browserState.partialText
      : ws.wsState.partialText;
  const activeSegments =
    recognitionMode === 'online_browser'
      ? browserSpeech.browserState.segments
      : ws.wsState.segments;
  const activeLangs =
    recognitionMode === 'online_browser'
      ? browserSpeech.browserState.detectedLanguages
      : ws.wsState.detectedLanguages.length > 0
        ? ws.wsState.detectedLanguages
        : fallbackDetectedLangs;

  const combinedOriginalText = [preservedOrigText, activeOrig].filter(Boolean).join(' ').trim();
  const combinedFinalText = [preservedFinalText, activeFinal].filter(Boolean).join(' ').trim();
  const combinedSegments = [...preservedSegments, ...activeSegments];
  const combinedDetectedLangs = Array.from(new Set([...preservedLangs, ...activeLangs]));
  const activeMetrics =
    recognitionMode === 'online_browser' ? browserSpeech.browserState.metrics : offlineMetrics;

  const isBusyRecording =
    recordingState === 'recording' ||
    recordingState === 'paused' ||
    recordingState === 'connecting' ||
    recordingState === 'finalizing';

  const commitActiveToPreserved = () => {
    if (combinedOriginalText) setPreservedOrigText(combinedOriginalText);
    if (combinedFinalText) setPreservedFinalText(combinedFinalText);
    if (combinedSegments.length > 0) setPreservedSegments(combinedSegments);
    if (combinedDetectedLangs.length > 0) setPreservedLangs(combinedDetectedLangs);
    ws.resetTranscript();
    browserSpeech.resetTranscript();
    setFallbackFinalText('');
    setFallbackDetectedLangs([]);
  };

  const handleSelectMode = (targetMode: RecognitionMode) => {
    if (targetMode === recognitionMode || isBusyRecording) return;
    if (targetMode === 'online_browser') {
      if (!browserSpeech.browserState.isSupported) {
        setBannerError(
          'Instant Browser Mic is not supported in this browser. Please use Chrome/Edge or stay in Local Offline Mode.'
        );
        return;
      }
      if (!onlineConsentAccepted) {
        setShowPrivacyModal(true);
        return;
      }
    }
    commitActiveToPreserved();
    setBannerError(null);
    setRecognitionMode(targetMode);
  };

  const handleAcceptPrivacyAndSwitch = () => {
    setOnlineConsentAccepted(true);
    setShowPrivacyModal(false);
    commitActiveToPreserved();
    setBannerError(null);
    setRecognitionMode('online_browser');
  };

  const handleFallbackToOffline = () => {
    if (isBusyRecording) {
      browserSpeech.cancelRecognition();
      setRecordingState('idle');
    }
    commitActiveToPreserved();
    setBannerError(null);
    setRecognitionMode('offline');
  };

  const handleStartStream = async () => {
    setBannerError(null);
    setSavedId(null);
    setEditedSourceText(null);
    setEditedText(null);
    setFallbackFinalText('');
    setFallbackDetectedLangs([]);

    if (recognitionMode === 'online_browser') {
      if (ws.wsState.connected) {
        ws.disconnect();
      }
      return browserSpeech.startRecognition();
    }

    browserSpeech.cancelRecognition();
    offlineStartTsRef.current = performance.now();
    setOfflineMetrics({ firstInterimMs: null, sttMs: null, translationMs: null, endToEndMs: null });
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
    if (recognitionMode === 'online_browser') {
      await browserSpeech.stopAndAwaitCompletion();
      return;
    }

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
            processing_time_ms: offlineMetrics.endToEndMs || 0,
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

  const handlePauseStream = () => {
    if (recognitionMode === 'online_browser') {
      browserSpeech.pauseRecognition();
    } else {
      ws.sendControl('pause');
    }
  };

  const handleResumeStream = () => {
    if (recognitionMode === 'online_browser') {
      browserSpeech.resumeRecognition();
    } else {
      ws.sendControl('resume');
    }
  };

  const handleCancelStream = () => {
    if (recognitionMode === 'online_browser') {
      browserSpeech.cancelRecognition();
    } else {
      if (ws.wsState.connected) {
        ws.sendControl('cancel');
        ws.disconnect();
      }
      ws.resetTranscript();
    }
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
        processing_time_ms: activeMetrics.endToEndMs || 0,
        model_name: recognitionMode === 'online_browser' ? 'browser-speech+indictrans2' : modelStatus?.model_name || 'small',
        model_device: recognitionMode === 'online_browser' ? 'browser+cpu' : modelStatus?.device || 'cpu',
        segments: combinedSegments,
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
    browserSpeech.resetTranscript();
    setPreservedOrigText('');
    setPreservedFinalText('');
    setPreservedSegments([]);
    setPreservedLangs([]);
    setFallbackFinalText('');
    setFallbackDetectedLangs([]);
    setEditedSourceText(null);
    setEditedText(null);
    setSavedId(null);
  };

  const activeError =
    bannerError ||
    (recognitionMode === 'online_browser' ? browserSpeech.browserState.error : ws.wsState.error);

  return (
    <div className="space-y-5">
      {showPrivacyModal && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Online Speech Recognition Privacy Warning"
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/60 p-4"
        >
          <div className="max-w-md w-full rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 p-5 shadow-xl space-y-4">
            <div className="flex items-start gap-3">
              <AlertTriangle className="w-6 h-6 text-amber-500 shrink-0 mt-0.5" />
              <div>
                <h2 className="text-base font-semibold text-slate-900 dark:text-white">
                  Enable Instant Browser Mic (Online)?
                </h2>
                <p className="mt-1.5 text-sm text-slate-600 dark:text-slate-300">
                  Instant Browser Mic uses your browser&apos;s Web Speech API, which streams microphone audio to
                  browser cloud speech servers (Google/Microsoft) for ~100–300 ms interim transcription. Translation
                  to English still runs locally on your machine via IndicTrans2.
                </p>
                <p className="mt-2 text-xs text-slate-500 dark:text-slate-400">
                  For 100% private, offline recognition, stay in <strong>Local Offline Mode</strong>.
                </p>
              </div>
            </div>
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setShowPrivacyModal(false)}
                className="rounded-lg border border-slate-300 dark:border-slate-600 px-3 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-700"
              >
                Stay Offline
              </button>
              <button
                type="button"
                onClick={handleAcceptPrivacyAndSwitch}
                className="rounded-lg bg-amber-600 hover:bg-amber-700 px-3 py-1.5 text-xs font-medium text-white"
              >
                I Understand, Enable Online Mode
              </button>
            </div>
          </div>
        </div>
      )}

      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
            LinguaVoice AI Live Translator
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Speak naturally in English, Tamil, Telugu, Malayalam, Hindi, or Kannada with live English translation.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <span
            className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium border ${
              isNetworkOnline
                ? 'border-emerald-200 bg-emerald-50 text-emerald-700 dark:border-emerald-800 dark:bg-emerald-950/40 dark:text-emerald-300'
                : 'border-slate-300 bg-slate-100 text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300'
            }`}
          >
            {isNetworkOnline ? <Wifi className="w-3.5 h-3.5" /> : <WifiOff className="w-3.5 h-3.5" />}
            {isNetworkOnline ? 'Network: Online' : 'Network: Offline'}
          </span>
          <ModelStatus status={modelStatus} />
        </div>
      </div>

      {/* Recognition Mode & Language Controls */}
      <div className="rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 p-3.5 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-medium text-slate-500 dark:text-slate-400">Recognition Mode:</span>
          <div
            className="inline-flex rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-900 p-1 text-xs"
            role="group"
            aria-label="Recognition Mode"
          >
            <button
              type="button"
              disabled={isBusyRecording}
              onClick={() => handleSelectMode('offline')}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium transition-colors disabled:opacity-50 ${
                recognitionMode === 'offline'
                  ? 'bg-indigo-600 text-white'
                  : 'text-slate-600 dark:text-slate-300 hover:bg-slate-200/70 dark:hover:bg-slate-700'
              }`}
            >
              <ShieldCheck className="w-3.5 h-3.5" /> Local Offline Mode
            </button>
            <button
              type="button"
              disabled={isBusyRecording}
              onClick={() => handleSelectMode('online_browser')}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium transition-colors disabled:opacity-50 ${
                recognitionMode === 'online_browser'
                  ? 'bg-amber-600 text-white'
                  : 'text-slate-600 dark:text-slate-300 hover:bg-slate-200/70 dark:hover:bg-slate-700'
              }`}
            >
              <Zap className="w-3.5 h-3.5" /> Instant Browser Mic (Online)
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3 text-xs">
          {recognitionMode === 'online_browser' ? (
            <label className="inline-flex items-center gap-1.5 text-slate-700 dark:text-slate-200">
              <span className="font-medium">Source:</span>
              <select
                aria-label="Online Source Language"
                disabled={isBusyRecording}
                value={onlineSourceLang}
                onChange={(e) => setOnlineSourceLang(e.target.value)}
                className="rounded-lg border border-slate-300 dark:border-slate-600 bg-white dark:bg-slate-900 px-2 py-1 text-xs"
              >
                {BROWSER_SOURCE_LANGUAGES.map((l) => (
                  <option key={l.code} value={l.code}>
                    {l.label}
                  </option>
                ))}
              </select>
            </label>
          ) : (
            <span className="inline-flex items-center gap-1 rounded-lg bg-indigo-50 dark:bg-indigo-950/40 px-2.5 py-1 text-indigo-700 dark:text-indigo-300 font-medium">
              Source: Auto-Detect (EN/TA/TE/ML/HI)
            </span>
          )}

          <label className="inline-flex items-center gap-1.5 text-slate-700 dark:text-slate-200">
            <span className="font-medium">Target:</span>
            <select
              aria-label="Target Language"
              value={targetLanguage}
              onChange={(e) => setTargetLanguage(e.target.value as 'en')}
              className="rounded-lg border border-slate-300 dark:border-slate-600 bg-white dark:bg-slate-900 px-2 py-1 text-xs"
            >
              <option value="en">English (en)</option>
            </select>
          </label>
        </div>
      </div>

      {/* Real-time Latency Indicators */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <LanguageDisplay
          detectedLanguages={combinedDetectedLangs}
          autoDetectEnabled={recognitionMode === 'offline' ? (appSettings?.auto_language_detection ?? true) : false}
          languageOverride={recognitionMode === 'online_browser' ? onlineSourceLang.split('-')[0] : (appSettings?.language_override ?? 'auto')}
        />

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="inline-flex items-center gap-1 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 px-2.5 py-1 text-slate-600 dark:text-slate-300">
            <Activity className="w-3.5 h-3.5 text-indigo-500" />
            Interim: <strong>{activeMetrics.firstInterimMs !== null ? `${activeMetrics.firstInterimMs} ms` : '—'}</strong>
            {' · '}
            Translate: <strong>{activeMetrics.translationMs !== null ? `${activeMetrics.translationMs} ms` : '—'}</strong>
            {' · '}
            E2E: <strong>{activeMetrics.endToEndMs !== null ? `${activeMetrics.endToEndMs} ms` : '—'}</strong>
          </span>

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
      </div>

      {activeError && (
        <div
          role="alert"
          className="rounded-xl border border-red-300 dark:border-red-800 bg-red-50 dark:bg-red-950/40 px-4 py-3 text-sm text-red-700 dark:text-red-300 flex flex-wrap items-center justify-between gap-2"
        >
          <span>{activeError}</span>
          {recognitionMode === 'online_browser' && browserSpeech.browserState.suggestOfflineFallback && (
            <button
              type="button"
              onClick={handleFallbackToOffline}
              className="rounded-lg bg-indigo-600 hover:bg-indigo-700 px-3 py-1 text-xs font-medium text-white"
            >
              Switch to Local Offline Mode
            </button>
          )}
        </div>
      )}

      <AudioRecorder
        recordingState={recordingState}
        onStateChange={setRecordingState}
        recognitionMode={recognitionMode}
        noiseSuppression={appSettings?.noise_suppression ?? true}
        echoCancellation={appSettings?.echo_cancellation ?? true}
        micSensitivity={appSettings?.mic_sensitivity ?? 1.0}
        wsConnected={recognitionMode === 'online_browser' ? browserSpeech.browserState.isListening : ws.wsState.connected}
        processingStatus={
          recognitionMode === 'online_browser'
            ? browserSpeech.browserState.translationStatus
            : ws.wsState.processingStatus
        }
        queuedSeconds={recognitionMode === 'online_browser' ? 0 : ws.wsState.queuedSeconds}
        onStartStream={handleStartStream}
        onPcmFrame={ws.sendPcmFrame}
        onPauseStream={handlePauseStream}
        onResumeStream={handleResumeStream}
        onStopStream={handleStopStream}
        onCancelStream={handleCancelStream}
      />

      {/* Processing Lifecycle & Automatic Orchestration Status */}
      <div className="rounded-xl border border-slate-200 dark:border-slate-700 bg-white/80 dark:bg-slate-800/80 px-4 py-2.5 text-xs flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-slate-700 dark:text-slate-200">
          <span className="font-semibold text-indigo-600 dark:text-indigo-400">Pipeline:</span>
          <span>
            {recordingState === 'recording'
              ? ws.wsState.translationStatus === 'translating'
                ? 'Translating through NLLB'
                : ws.wsState.processingStatus === 'transcribing'
                  ? 'Transcribing speech'
                  : 'Evaluating audio & detecting language'
              : combinedFinalText
                ? 'Completed · English translation completed successfully.'
                : 'Ready · Automatic Base/Small Whisper + NLLB-200 orchestration'}
          </span>
        </div>
        <span className="text-slate-500 dark:text-slate-400">
          Auto Model: <strong>{modelStatus?.model_name ? `Whisper ${modelStatus.model_name.toUpperCase()} INT8` : 'Auto'}</strong>
        </span>
      </div>

      <div
        className={`grid gap-4 ${
          displayMode === 'both' ? 'grid-cols-1 lg:grid-cols-2' : 'grid-cols-1'
        }`}
      >
        {(displayMode === 'both' || displayMode === 'transcription') && (
          <TranscriptionPanel
            finalText={combinedOriginalText}
            partialText={activePartialOrig}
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
            partialText={activePartial}
            editedText={editedText}
            onEditText={setEditedText}
            onSaveSession={handleSave}
            onClear={handleClear}
            segments={combinedSegments}
            isSaving={isSaving}
            savedId={savedId}
            translationStatus={
              recognitionMode === 'online_browser'
                ? browserSpeech.browserState.translationStatus
                : ws.wsState.translationStatus
            }
          />
        )}
      </div>
    </div>
  );
}
