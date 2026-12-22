import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Download,
  Headphones,
  MessageSquare,
  RotateCcw,
  Save,
  ShieldCheck,
  UserCheck,
  Users,
  Volume2,
  VolumeX,
  Wifi,
  WifiOff,
  Zap,
} from 'lucide-react';
import { AudioRecorder } from '../components/AudioRecorder';
import { ModelStatus } from '../components/ModelStatus';
import { useBrowserSpeech } from '../hooks/useBrowserSpeech';
import { useSpeechSynthesis } from '../hooks/useSpeechSynthesis';
import { useWebSocketTranslation } from '../hooks/useWebSocket';
import {
  fetchModelStatus,
  fetchSettings,
  loadModel,
  recommendModel,
  resetConversationSession,
  saveHistorySession,
  translateLiveText,
  uploadAndTranslateAudio,
} from '../services/api';
import type {
  AppSettings,
  ConversationLang,
  ConversationTurnItem,
  ModelStatus as ModelStatusType,
  PerformanceProfile,
  RecognitionMode,
  RecordingState,
  WhisperModelId,
} from '../types';

const CONVERSATION_LANGUAGES: Array<{ code: ConversationLang; label: string; bcp47: string }> = [
  { code: 'en', label: 'English', bcp47: 'en-IN' },
  { code: 'ta', label: 'Tamil (தமிழ்)', bcp47: 'ta-IN' },
  { code: 'te', label: 'Telugu (తెలుగు)', bcp47: 'te-IN' },
  { code: 'ml', label: 'Malayalam (മലയാളം)', bcp47: 'ml-IN' },
  { code: 'kn', label: 'Kannada (ಕನ್ನಡ)', bcp47: 'kn-IN' },
  { code: 'hi', label: 'Hindi (हिन्दी)', bcp47: 'hi-IN' },
];

const PROFILE_TO_MODEL: Record<Exclude<PerformanceProfile, 'auto'>, WhisperModelId> = {
  ultra_fast: 'tiny',
  fast: 'base',
  balanced: 'small',
  accuracy: 'medium',
};

export function ConversationMode() {
  const [sessionId, setSessionId] = useState<string>(() => `conv-${Date.now()}`);
  const [personALang, setPersonALang] = useState<ConversationLang>('ta');
  const [personBLang, setPersonBLang] = useState<ConversationLang>('en');
  const [activeSpeaker, setActiveSpeaker] = useState<'A' | 'B'>('A');
  const [speakerSelectionMode, setSpeakerSelectionMode] = useState<'manual' | 'auto'>('manual');
  const [recognitionMode, setRecognitionMode] = useState<RecognitionMode>('offline');
  const [performanceProfile, setPerformanceProfile] = useState<PerformanceProfile>('auto');
  const [recordingState, setRecordingState] = useState<RecordingState>('idle');

  const [onlineConsentAccepted, setOnlineConsentAccepted] = useState(false);
  const [showPrivacyModal, setShowPrivacyModal] = useState(false);
  const [isNetworkOnline, setIsNetworkOnline] = useState(
    typeof navigator !== 'undefined' ? navigator.onLine : true
  );

  const [autoSpeak, setAutoSpeak] = useState(false);
  const [modelStatus, setModelStatus] = useState<ModelStatusType | null>(null);
  const [appSettings, setAppSettings] = useState<AppSettings | null>(null);
  const [turns, setTurns] = useState<ConversationTurnItem[]>([]);
  const [bannerError, setBannerError] = useState<string | null>(null);
  const [savedNotice, setSavedNotice] = useState<string | null>(null);
  const [isSaving, setIsSaving] = useState(false);
  const [isUploading, setIsUploading] = useState(false);

  const processedOfflineSegIdsRef = useRef<Set<string>>(new Set());
  const offlineTurnCounterRef = useRef<number>(0);
  const processedBrowserCountRef = useRef<number>(0);
  const gatedByTtsRef = useRef<boolean>(false);

  const activeSourceLang: ConversationLang = activeSpeaker === 'A' ? personALang : personBLang;
  const activeTargetLang: ConversationLang = activeSpeaker === 'A' ? personBLang : personALang;
  const activeBcp47 = useMemo(
    () => CONVERSATION_LANGUAGES.find((l) => l.code === activeSourceLang)?.bcp47 || 'en-IN',
    [activeSourceLang]
  );

  const ws = useWebSocketTranslation();
  const browserSpeech = useBrowserSpeech({
    sourceLanguage: activeBcp47,
    targetLanguage: activeTargetLang,
    grammarCorrection: appSettings?.grammar_correction ?? false,
  });

  const handleTtsSpeakingChange = useCallback(
    (speaking: boolean) => {
      if (recognitionMode === 'online_browser' && recordingState === 'recording') {
        if (speaking && !gatedByTtsRef.current) {
          gatedByTtsRef.current = true;
          browserSpeech.pauseRecognition();
        } else if (!speaking && gatedByTtsRef.current) {
          gatedByTtsRef.current = false;
          browserSpeech.resumeRecognition();
        }
      }
    },
    [browserSpeech, recognitionMode, recordingState]
  );

  const tts = useSpeechSynthesis({ onSpeakingChange: handleTtsSpeakingChange });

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

  // Append finalized turns from Instant Browser Mic mode
  useEffect(() => {
    if (recognitionMode !== 'online_browser') return;
    const segs = browserSpeech.browserState.segments;
    if (segs.length <= processedBrowserCountRef.current) return;

    const newSegs = segs.slice(processedBrowserCountRef.current);
    processedBrowserCountRef.current = segs.length;

    const added: ConversationTurnItem[] = newSegs.map((s) => ({
      utterance_id: `${sessionId}-b-${s.segment_index}`,
      speaker: activeSpeaker,
      source_lang: s.detected_language || activeSourceLang,
      target_lang: activeTargetLang,
      original_text: s.original_text || '',
      translated_text: s.english_text,
      is_final: true,
      confidence_label: s.validation_status === 'valid' ? 'high' : 'low',
      processing_time_ms: browserSpeech.browserState.metrics.translationMs ?? undefined,
      translator_engine: browserSpeech.browserState.translatorEngine,
      timestamp: new Date().toLocaleTimeString(),
    }));
    setTurns((prev) => [...prev, ...added]);

    if (autoSpeak) {
      added.forEach((t) => {
        if (t.translated_text && t.confidence_label !== 'low') {
          tts.enqueueSpeak(t.translated_text, t.target_lang);
        }
      });
    }
  }, [
    activeSourceLang,
    activeSpeaker,
    activeTargetLang,
    autoSpeak,
    browserSpeech.browserState.metrics.translationMs,
    browserSpeech.browserState.segments,
    browserSpeech.browserState.translatorEngine,
    recognitionMode,
    sessionId,
    tts,
  ]);

  // Append finalized turns from Local Offline Mode (with language-assisted speaker inference when auto)
  useEffect(() => {
    if (recognitionMode !== 'offline') return;
    const segs = ws.wsState.segments;
    const wsSession = ws.wsState.sessionId || 'ws';
    for (const seg of segs) {
      if (!seg.is_final || !seg.english_text) continue;
      const key = `${wsSession}-${seg.segment_index}-${seg.start_time}-${seg.original_text || ''}`;
      if (processedOfflineSegIdsRef.current.has(key)) continue;
      processedOfflineSegIdsRef.current.add(key);

      let inferredSpeaker: 'A' | 'B' = activeSpeaker;
      if (speakerSelectionMode === 'auto' && personALang !== personBLang) {
        if (seg.detected_language === personALang) inferredSpeaker = 'A';
        else if (seg.detected_language === personBLang) inferredSpeaker = 'B';
      }

      const tgtLang: ConversationLang = inferredSpeaker === 'A' ? personBLang : personALang;
      const uttId = `${sessionId}-off-${wsSession}-${seg.segment_index}-${offlineTurnCounterRef.current++}`;

      // If inferred speaker flipped target away from current WS target_language, re-translate text cleanly
      if (tgtLang !== activeTargetLang && seg.original_text) {
        void translateLiveText({
          text: seg.original_text,
          source_language: seg.detected_language || 'auto',
          target_language: tgtLang,
          is_final: true,
          session_id: sessionId,
          utterance_id: uttId,
          speaker: inferredSpeaker,
        }).then((res) => {
          const item: ConversationTurnItem = {
            utterance_id: uttId,
            speaker: inferredSpeaker,
            source_lang: res.detected_language,
            target_lang: tgtLang,
            original_text: res.original_text,
            translated_text: res.translated_text,
            is_final: true,
            confidence_label: res.confidence_label,
            quality_issues: res.quality_issues,
            processing_time_ms: res.processing_time_ms,
            translator_engine: res.translator_engine,
            timestamp: new Date().toLocaleTimeString(),
          };
          setTurns((prev) => [...prev, item]);
          if (autoSpeak && item.confidence_label !== 'low') {
            tts.enqueueSpeak(item.translated_text, item.target_lang);
          }
        });
      } else {
        const item: ConversationTurnItem = {
          utterance_id: uttId,
          speaker: inferredSpeaker,
          source_lang: seg.detected_language,
          target_lang: tgtLang,
          original_text: seg.original_text || '',
          translated_text: seg.english_text,
          is_final: true,
          confidence_label: seg.validation_status === 'valid' ? 'high' : 'low',
          timestamp: new Date().toLocaleTimeString(),
        };
        setTurns((prev) => [...prev, item]);
        if (autoSpeak && item.confidence_label !== 'low') {
          tts.enqueueSpeak(item.translated_text, item.target_lang);
        }
      }
    }
  }, [
    activeSpeaker,
    activeTargetLang,
    autoSpeak,
    personALang,
    personBLang,
    recognitionMode,
    sessionId,
    speakerSelectionMode,
    tts,
    ws.wsState.segments,
  ]);

  const isBusyRecording =
    recordingState === 'recording' ||
    recordingState === 'paused' ||
    recordingState === 'connecting' ||
    recordingState === 'finalizing';

  const handleProfileChange = async (profile: PerformanceProfile) => {
    setPerformanceProfile(profile);
    try {
      let targetModel: WhisperModelId;
      if (profile === 'auto') {
        const rec = await recommendModel({
          language: speakerSelectionMode === 'manual' ? activeSourceLang : 'auto',
          profile: 'auto',
        });
        targetModel = rec.recommended_model;
      } else {
        targetModel = PROFILE_TO_MODEL[profile];
      }
      const updated = await loadModel(targetModel, appSettings?.preferred_device || 'auto');
      setModelStatus(updated);
    } catch {
      setBannerError(`Unable to switch offline Whisper model for '${profile}' mode.`);
    }
  };

  const handleSelectMode = (mode: RecognitionMode) => {
    if (mode === recognitionMode || isBusyRecording) return;
    if (mode === 'online_browser') {
      if (!browserSpeech.browserState.isSupported) {
        setBannerError('Instant Browser Mic is not supported in this browser. Staying in Local Offline Mode.');
        return;
      }
      if (!onlineConsentAccepted) {
        setShowPrivacyModal(true);
        return;
      }
    }
    setBannerError(null);
    setRecognitionMode(mode);
  };

  const handleStartStream = async () => {
    setBannerError(null);
    setSavedNotice(null);
    if (recognitionMode === 'online_browser') {
      if (ws.wsState.connected) ws.disconnect();
      return browserSpeech.startRecognition();
    }
    browserSpeech.cancelRecognition();
    const srcLang = speakerSelectionMode === 'manual' ? activeSourceLang : 'auto';
    let beamToUse = performanceProfile === 'ultra_fast' || performanceProfile === 'fast' ? 1 : 2;
    let isFast = performanceProfile === 'ultra_fast' || performanceProfile === 'fast';

    if (performanceProfile === 'auto') {
      try {
        const rec = await recommendModel({ language: srcLang, profile: 'auto' });
        beamToUse = rec.beam_size;
        isFast = rec.recommended_model === 'tiny' || rec.recommended_model === 'base';
        if (modelStatus?.model_name !== rec.recommended_model) {
          const updated = await loadModel(rec.recommended_model, appSettings?.preferred_device || 'auto');
          setModelStatus(updated);
        }
      } catch {
        // Keep current loaded model if recommendation lookup fails
      }
    }

    return ws.connectAndStart({
      language_override: srcLang,
      target_language: activeTargetLang,
      grammar_correction: appSettings?.grammar_correction,
      vad_enabled: appSettings?.vad_enabled,
      vad_threshold: appSettings?.vad_threshold,
      silence_duration_ms: isFast ? 450 : appSettings?.silence_duration_ms,
      min_window_seconds: isFast ? 1.2 : undefined,
      window_seconds: appSettings?.stream_window_seconds,
      overlap_seconds: appSettings?.stream_overlap_seconds,
      enable_fallback: appSettings?.enable_fallback_translation,
      beam_size: beamToUse,
      enable_partials: false,
    });
  };

  const handleStopStream = async () => {
    if (recognitionMode === 'online_browser') {
      await browserSpeech.stopAndAwaitCompletion();
      return;
    }
    if (ws.wsState.connected) {
      await ws.stopAndAwaitCompletion();
      ws.disconnect();
    }
  };

  const handlePauseStream = () => {
    if (recognitionMode === 'online_browser') browserSpeech.pauseRecognition();
    else ws.sendControl('pause');
  };

  const handleResumeStream = () => {
    if (recognitionMode === 'online_browser') browserSpeech.resumeRecognition();
    else ws.sendControl('resume');
  };

  const handleCancelStream = () => {
    if (recognitionMode === 'online_browser') browserSpeech.cancelRecognition();
    else {
      if (ws.wsState.connected) {
        ws.sendControl('cancel');
        ws.disconnect();
      }
    }
  };

  const handleUploadAudio = async (file: File) => {
    setBannerError(null);
    setSavedNotice(null);
    setIsUploading(true);
    try {
      const res = await uploadAndTranslateAudio(file, {
        performance_profile: performanceProfile,
        target_language: activeTargetLang,
        auto_detect: true,
      });
      fetchModelStatus().then(setModelStatus).catch(() => {});
      const detectedLang = res.language_metadata?.primary_language || activeSourceLang;

      let inferredSpeaker: 'A' | 'B' = activeSpeaker;
      if (personALang !== personBLang) {
        if (detectedLang === personALang) inferredSpeaker = 'A';
        else if (detectedLang === personBLang) inferredSpeaker = 'B';
      }

      const tgtLang: ConversationLang = inferredSpeaker === 'A' ? personBLang : personALang;
      const uttId = `${sessionId}-upload-${offlineTurnCounterRef.current++}`;
      const originalFromSegs = res.segments
        .map((s) => s.original_text || s.english_text)
        .filter(Boolean)
        .join(' ')
        .trim();
      let finalTranslated = res.english_text || '';

      // If detected language matched the initial activeTargetLang (so backend routed to the same lang),
      // re-translate original text directly to the inferred speaker's target language.
      if (tgtLang !== activeTargetLang && originalFromSegs) {
        const tr = await translateLiveText({
          text: originalFromSegs,
          source_language: detectedLang || 'auto',
          target_language: tgtLang,
          is_final: true,
          session_id: sessionId,
          utterance_id: uttId,
          speaker: inferredSpeaker,
        });
        finalTranslated = tr.translated_text || finalTranslated;
      }

      if (!finalTranslated) {
        setBannerError('No speech could be recognized in the uploaded audio file.');
        return;
      }

      const item: ConversationTurnItem = {
        utterance_id: uttId,
        speaker: inferredSpeaker,
        source_lang: detectedLang,
        target_lang: tgtLang,
        original_text: originalFromSegs || file.name,
        translated_text: finalTranslated,
        is_final: true,
        confidence_label: res.status === 'completed' ? 'high' : 'low',
        processing_time_ms: res.processing_time_ms,
        timestamp: new Date().toLocaleTimeString(),
      };
      setTurns((prev) => [...prev, item]);
      if (autoSpeak && item.confidence_label !== 'low') {
        tts.enqueueSpeak(item.translated_text, item.target_lang);
      }
      setRecordingState('completed');
    } catch {
      setBannerError('Failed to process the uploaded audio file. Supported formats: WAV, MP3, M4A, OGG, FLAC, WEBM, AAC.');
    } finally {
      setIsUploading(false);
    }
  };

  const handleResetConversation = async () => {
    tts.cancelSpeech();
    ws.resetTranscript();
    browserSpeech.resetTranscript();
    processedOfflineSegIdsRef.current.clear();
    processedBrowserCountRef.current = 0;
    setTurns([]);
    setSavedNotice(null);
    try {
      await resetConversationSession(sessionId);
    } catch {
      // ignore
    }
    setSessionId(`conv-${Date.now()}`);
  };

  const handleSaveConversation = async () => {
    if (turns.length === 0) return;
    setIsSaving(true);
    try {
      const origAll = turns.map((t) => `[Person ${t.speaker}] ${t.original_text}`).join('\n');
      const transAll = turns.map((t) => `[Person ${t.speaker} -> ${t.target_lang}] ${t.translated_text}`).join('\n');
      const langs = Array.from(new Set(turns.flatMap((t) => [t.source_lang, t.target_lang])));
      const saved = await saveHistorySession({
        title: `Conversation (${personALang.toUpperCase()} <-> ${personBLang.toUpperCase()}) ${new Date().toLocaleTimeString()}`,
        source_type: 'microphone',
        detected_languages: langs,
        original_source_text: origAll,
        original_english_text: transAll,
        audio_duration_seconds: 0,
        processing_time_ms: 0,
        model_name: recognitionMode === 'online_browser' ? 'browser+indictrans2' : modelStatus?.model_name || 'small',
        model_device: modelStatus?.device || 'cpu',
      });
      setSavedNotice(`Saved conversation (${saved.id.slice(0, 8)})`);
    } catch {
      setBannerError('Failed to save conversation.');
    } finally {
      setIsSaving(false);
    }
  };

  const handleExportTxt = () => {
    if (turns.length === 0) return;
    const content = turns
      .map((t) => `[${t.timestamp}] Person ${t.speaker} (${t.source_lang} -> ${t.target_lang}):\n  Original: ${t.original_text}\n  Translation: ${t.translated_text}`)
      .join('\n\n');
    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `conversation-${sessionId}.txt`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const liveOrigPartial =
    recognitionMode === 'online_browser'
      ? browserSpeech.browserState.partialOriginalText
      : ws.wsState.partialOriginalText;
  const liveTransPartial =
    recognitionMode === 'online_browser'
      ? browserSpeech.browserState.partialText
      : ws.wsState.partialText;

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
                <h2 className="text-base font-semibold">Enable Instant Browser Mic (Online)?</h2>
                <p className="mt-1.5 text-sm text-slate-600 dark:text-slate-300">
                  Browser SpeechRecognition streams microphone audio to external browser speech servers
                  (Google/Microsoft). Local translation still runs offline on your machine.
                </p>
              </div>
            </div>
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setShowPrivacyModal(false)}
                className="rounded-lg border border-slate-300 dark:border-slate-600 px-3 py-1.5 text-xs font-medium"
              >
                Stay Offline
              </button>
              <button
                type="button"
                onClick={() => {
                  setOnlineConsentAccepted(true);
                  setShowPrivacyModal(false);
                  setRecognitionMode('online_browser');
                }}
                className="rounded-lg bg-amber-600 hover:bg-amber-700 px-3 py-1.5 text-xs font-medium text-white"
              >
                I Understand, Enable Online
              </button>
            </div>
          </div>
        </div>
      )}

      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight flex items-center gap-2">
            <Users className="w-6 h-6 text-indigo-600" /> Two-Person Conversation Mode
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Bidirectional real-time interpreter across all 30 language pairs (EN, TA, TE, ML, KN, HI).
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
            {isNetworkOnline ? 'Online' : 'Offline'}
          </span>
          <ModelStatus status={modelStatus} />
        </div>
      </div>

      {/* Person A / B & Mode Config */}
      <div className="rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 p-4 space-y-4">
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
          <label className="flex flex-col gap-1">
            <span className="font-semibold text-indigo-600 dark:text-indigo-400">Person A Language</span>
            <select
              aria-label="Person A Language"
              disabled={isBusyRecording}
              value={personALang}
              onChange={(e) => setPersonALang(e.target.value as ConversationLang)}
              className="rounded-lg border border-slate-300 dark:border-slate-600 bg-white dark:bg-slate-900 px-2.5 py-2"
            >
              {CONVERSATION_LANGUAGES.map((l) => (
                <option key={l.code} value={l.code}>{l.label}</option>
              ))}
            </select>
          </label>

          <label className="flex flex-col gap-1">
            <span className="font-semibold text-emerald-600 dark:text-emerald-400">Person B Language</span>
            <select
              aria-label="Person B Language"
              disabled={isBusyRecording}
              value={personBLang}
              onChange={(e) => setPersonBLang(e.target.value as ConversationLang)}
              className="rounded-lg border border-slate-300 dark:border-slate-600 bg-white dark:bg-slate-900 px-2.5 py-2"
            >
              {CONVERSATION_LANGUAGES.map((l) => (
                <option key={l.code} value={l.code}>{l.label}</option>
              ))}
            </select>
          </label>

          <label className="flex flex-col gap-1">
            <span className="font-semibold text-slate-600 dark:text-slate-300">Speaker Detection</span>
            <select
              aria-label="Speaker Selection Mode"
              value={speakerSelectionMode}
              onChange={(e) => setSpeakerSelectionMode(e.target.value as 'manual' | 'auto')}
              className="rounded-lg border border-slate-300 dark:border-slate-600 bg-white dark:bg-slate-900 px-2.5 py-2"
            >
              <option value="manual">Manual Turn-Taking (Recommended)</option>
              <option value="auto">Auto (Language-Assisted)</option>
            </select>
          </label>

          <label className="flex flex-col gap-1">
            <span className="font-semibold text-slate-600 dark:text-slate-300">Performance Profile</span>
            <select
              aria-label="Performance Profile"
              disabled={isBusyRecording}
              value={performanceProfile}
              onChange={(e) => void handleProfileChange(e.target.value as PerformanceProfile)}
              className="rounded-lg border border-slate-300 dark:border-slate-600 bg-white dark:bg-slate-900 px-2.5 py-2"
            >
              <option value="auto">Smart Auto (Recommended)</option>
              <option value="ultra_fast">Ultra-Fast Mode (Whisper Tiny INT8 - Best for English)</option>
              <option value="fast">Fast Mode (Whisper Base INT8)</option>
              <option value="balanced">Balanced Mode (Whisper Small INT8)</option>
              <option value="accuracy">Accuracy Mode (Whisper Medium INT8 - Best for Indic)</option>
            </select>
          </label>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-slate-200 dark:border-slate-700">
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <button
              type="button"
              disabled={isBusyRecording}
              onClick={() => handleSelectMode('offline')}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium ${
                recognitionMode === 'offline'
                  ? 'bg-indigo-600 text-white'
                  : 'bg-slate-100 dark:bg-slate-900 text-slate-600 dark:text-slate-300'
              }`}
            >
              <ShieldCheck className="w-3.5 h-3.5" /> Local Offline Mode
            </button>
            <button
              type="button"
              disabled={isBusyRecording}
              onClick={() => handleSelectMode('online_browser')}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium ${
                recognitionMode === 'online_browser'
                  ? 'bg-amber-600 text-white'
                  : 'bg-slate-100 dark:bg-slate-900 text-slate-600 dark:text-slate-300'
              }`}
            >
              <Zap className="w-3.5 h-3.5" /> Instant Browser Mic (Online)
            </button>
          </div>

          {/* Active Speaker Turn-Taking Buttons */}
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="text-slate-500">Active Turn:</span>
            <button
              type="button"
              onClick={() => setActiveSpeaker('A')}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-semibold border ${
                activeSpeaker === 'A'
                  ? 'border-indigo-600 bg-indigo-50 text-indigo-700 dark:bg-indigo-950/60 dark:text-indigo-300'
                  : 'border-slate-300 dark:border-slate-600 text-slate-600 dark:text-slate-300'
              }`}
            >
              <UserCheck className="w-3.5 h-3.5" /> Person A ({personALang.toUpperCase()} → {personBLang.toUpperCase()})
            </button>
            <button
              type="button"
              onClick={() => setActiveSpeaker('B')}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-semibold border ${
                activeSpeaker === 'B'
                  ? 'border-emerald-600 bg-emerald-50 text-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-300'
                  : 'border-slate-300 dark:border-slate-600 text-slate-600 dark:text-slate-300'
              }`}
            >
              <UserCheck className="w-3.5 h-3.5" /> Person B ({personBLang.toUpperCase()} → {personALang.toUpperCase()})
            </button>
          </div>
        </div>

        {/* TTS Speech-to-Speech Controls */}
        <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-slate-200 dark:border-slate-700 text-xs">
          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={() => setAutoSpeak(!autoSpeak)}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium border ${
                autoSpeak
                  ? 'border-indigo-500 bg-indigo-50 text-indigo-700 dark:bg-indigo-950/50 dark:text-indigo-300'
                  : 'border-slate-300 dark:border-slate-600 text-slate-600 dark:text-slate-300'
              }`}
            >
              {autoSpeak ? <Volume2 className="w-3.5 h-3.5" /> : <VolumeX className="w-3.5 h-3.5" />}
              Voice Output: {autoSpeak ? 'ON' : 'OFF'}
            </button>

            <label className="inline-flex items-center gap-1.5">
              <span>Rate: {tts.rate.toFixed(1)}x</span>
              <input
                type="range"
                min="0.7"
                max="1.5"
                step="0.1"
                value={tts.rate}
                onChange={(e) => tts.setRate(Number(e.target.value))}
                className="w-20"
              />
            </label>

            <label className="inline-flex items-center gap-1.5">
              <span>Vol: {Math.round(tts.volume * 100)}%</span>
              <input
                type="range"
                min="0"
                max="1"
                step="0.1"
                value={tts.volume}
                onChange={(e) => tts.setVolume(Number(e.target.value))}
                className="w-20"
              />
            </label>

            {tts.isSpeaking && (
              <button
                type="button"
                onClick={tts.cancelSpeech}
                className="rounded-lg bg-red-600 text-white px-2.5 py-1 font-medium"
              >
                Stop Voice
              </button>
            )}
          </div>

          <span className="inline-flex items-center gap-1 text-slate-500 dark:text-slate-400">
            <Headphones className="w-3.5 h-3.5" />
            Single-mic mode: use turn-taking &amp; headphones when voice output is ON to avoid echo.
          </span>
        </div>
      </div>

      {bannerError && (
        <div role="alert" className="rounded-xl border border-red-300 bg-red-50 dark:bg-red-950/40 px-4 py-2.5 text-sm text-red-700 dark:text-red-300">
          {bannerError}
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
        onUploadFile={handleUploadAudio}
        isUploading={isUploading}
      />

      {/* Live Provisional Turn */}
      {(liveOrigPartial || liveTransPartial) && (
        <div className="rounded-2xl border border-amber-200 dark:border-amber-800 bg-amber-50/70 dark:bg-amber-950/30 p-4 space-y-1.5">
          <div className="text-xs font-semibold text-amber-700 dark:text-amber-300 flex items-center gap-1.5">
            <Activity className="w-3.5 h-3.5" />
            Live Provisional (Person {activeSpeaker}: {activeSourceLang.toUpperCase()} → {activeTargetLang.toUpperCase()})
          </div>
          <p className="text-sm text-slate-800 dark:text-slate-100">{liveOrigPartial || '...'}</p>
          <p className="text-sm font-medium text-indigo-700 dark:text-indigo-300">{liveTransPartial || 'Translating...'}</p>
        </div>
      )}

      {/* Conversation Chat History */}
      <div className="rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-slate-200 dark:border-slate-700">
          <h2 className="text-sm font-semibold flex items-center gap-2">
            <MessageSquare className="w-4 h-4 text-indigo-600" /> Conversation Turns ({turns.length})
          </h2>
          <div className="flex flex-wrap items-center gap-2 text-xs">
            {savedNotice && (
              <span className="inline-flex items-center gap-1 text-emerald-600 dark:text-emerald-400">
                <CheckCircle2 className="w-3.5 h-3.5" /> {savedNotice}
              </span>
            )}
            <button
              type="button"
              onClick={handleExportTxt}
              disabled={turns.length === 0}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-300 dark:border-slate-600 px-2.5 py-1 disabled:opacity-50"
            >
              <Download className="w-3.5 h-3.5" /> Export TXT
            </button>
            <button
              type="button"
              onClick={handleSaveConversation}
              disabled={turns.length === 0 || isSaving}
              className="inline-flex items-center gap-1 rounded-lg bg-indigo-600 text-white px-2.5 py-1 disabled:opacity-50"
            >
              <Save className="w-3.5 h-3.5" /> Save
            </button>
            <button
              type="button"
              onClick={handleResetConversation}
              className="inline-flex items-center gap-1 rounded-lg border border-red-300 text-red-600 dark:border-red-800 dark:text-red-400 px-2.5 py-1"
            >
              <RotateCcw className="w-3.5 h-3.5" /> Reset Conversation
            </button>
          </div>
        </div>

        {turns.length === 0 ? (
          <p className="text-sm text-slate-500 dark:text-slate-400 py-8 text-center">
            Select Person A &amp; Person B languages, click <strong>Start Recording</strong>, and speak naturally.
          </p>
        ) : (
          <div className="space-y-3 max-h-[420px] overflow-y-auto pr-1">
            {turns.map((turn) => (
              <div
                key={turn.utterance_id}
                className={`rounded-xl p-3 border text-sm ${
                  turn.speaker === 'A'
                    ? 'border-indigo-200 bg-indigo-50/50 dark:border-indigo-900 dark:bg-indigo-950/30'
                    : 'border-emerald-200 bg-emerald-50/50 dark:border-emerald-900 dark:bg-emerald-950/30'
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs mb-1">
                  <span className="font-semibold">
                    Person {turn.speaker} ({turn.source_lang.toUpperCase()} → {turn.target_lang.toUpperCase()}) · {turn.timestamp}
                  </span>
                  <div className="flex items-center gap-2">
                    <span
                      className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${
                        turn.confidence_label === 'high'
                          ? 'bg-emerald-100 text-emerald-700 dark:bg-emerald-900/50 dark:text-emerald-300'
                          : turn.confidence_label === 'medium'
                            ? 'bg-amber-100 text-amber-700'
                            : 'bg-red-100 text-red-700'
                      }`}
                    >
                      Confidence: {turn.confidence_label}
                    </span>
                    {turn.processing_time_ms !== undefined && (
                      <span className="text-slate-500">{turn.processing_time_ms} ms</span>
                    )}
                    <button
                      type="button"
                      onClick={() => tts.speakNow(turn.translated_text, turn.target_lang)}
                      className="inline-flex items-center gap-1 rounded border border-slate-300 dark:border-slate-600 px-2 py-0.5 hover:bg-white dark:hover:bg-slate-800"
                      title="Play translated voice"
                    >
                      <Volume2 className="w-3 h-3" /> Play
                    </button>
                  </div>
                </div>
                <p className="text-slate-700 dark:text-slate-200">{turn.original_text}</p>
                <p className="mt-1 font-medium text-slate-900 dark:text-white">{turn.translated_text}</p>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
