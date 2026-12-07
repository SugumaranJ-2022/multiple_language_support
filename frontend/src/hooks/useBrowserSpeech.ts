import { useCallback, useEffect, useRef, useState } from 'react';
import { translateLiveText } from '../services/api';
import type { LatencyMetrics, Segment } from '../types';

export interface BrowserLanguageOption {
  code: string;
  shortCode: string;
  label: string;
}

export const BROWSER_SOURCE_LANGUAGES: BrowserLanguageOption[] = [
  { code: 'en-IN', shortCode: 'en', label: 'English' },
  { code: 'ta-IN', shortCode: 'ta', label: 'Tamil (தமிழ்)' },
  { code: 'te-IN', shortCode: 'te', label: 'Telugu (తెలుగు)' },
  { code: 'kn-IN', shortCode: 'kn', label: 'Kannada (ಕನ್ನಡ)' },
  { code: 'ml-IN', shortCode: 'ml', label: 'Malayalam (മലയാളം)' },
  { code: 'hi-IN', shortCode: 'hi', label: 'Hindi (हिन्दी)' },
];

interface SpeechRecognitionAlternativeLike {
  transcript: string;
  confidence: number;
}

interface SpeechRecognitionResultLike {
  isFinal: boolean;
  length: number;
  [index: number]: SpeechRecognitionAlternativeLike;
}

interface SpeechRecognitionEventLike extends Event {
  resultIndex: number;
  results: {
    length: number;
    [index: number]: SpeechRecognitionResultLike;
  };
}

interface SpeechRecognitionErrorEventLike extends Event {
  error: string;
  message?: string;
}

interface SpeechRecognitionInstance extends EventTarget {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  maxAlternatives: number;
  start: () => void;
  stop: () => void;
  abort: () => void;
  onstart: ((this: SpeechRecognitionInstance, ev: Event) => void) | null;
  onresult: ((this: SpeechRecognitionInstance, ev: SpeechRecognitionEventLike) => void) | null;
  onerror: ((this: SpeechRecognitionInstance, ev: SpeechRecognitionErrorEventLike) => void) | null;
  onend: ((this: SpeechRecognitionInstance, ev: Event) => void) | null;
}

type SpeechRecognitionCtor = new () => SpeechRecognitionInstance;

function getSpeechRecognitionCtor(): SpeechRecognitionCtor | null {
  if (typeof window === 'undefined') return null;
  const w = window as unknown as {
    SpeechRecognition?: SpeechRecognitionCtor;
    webkitSpeechRecognition?: SpeechRecognitionCtor;
  };
  return w.SpeechRecognition || w.webkitSpeechRecognition || null;
}

export interface BrowserSpeechState {
  isSupported: boolean;
  isListening: boolean;
  isPaused: boolean;
  partialOriginalText: string;
  finalOriginalText: string;
  partialText: string;
  finalText: string;
  segments: Segment[];
  detectedLanguages: string[];
  translationStatus: string;
  translatorEngine: string;
  error: string | null;
  suggestOfflineFallback: boolean;
  metrics: LatencyMetrics;
}

export function useBrowserSpeech(options?: {
  sourceLanguage?: string;
  targetLanguage?: string;
  grammarCorrection?: boolean;
}) {
  const sourceLanguage = options?.sourceLanguage || 'ta-IN';
  const targetLanguage = options?.targetLanguage || 'en';
  const grammarCorrection = options?.grammarCorrection ?? false;
  const isSupported = getSpeechRecognitionCtor() !== null;

  const [state, setState] = useState<BrowserSpeechState>({
    isSupported,
    isListening: false,
    isPaused: false,
    partialOriginalText: '',
    finalOriginalText: '',
    partialText: '',
    finalText: '',
    segments: [],
    detectedLanguages: [],
    translationStatus: 'idle',
    translatorEngine: 'indictrans2',
    error: null,
    suggestOfflineFallback: false,
    metrics: {
      firstInterimMs: null,
      sttMs: null,
      translationMs: null,
      endToEndMs: null,
    },
  });

  const recognitionRef = useRef<SpeechRecognitionInstance | null>(null);
  const wantListeningRef = useRef(false);
  const isPausedRef = useRef(false);
  const reconnectCountRef = useRef(0);
  const sessionStartMsRef = useRef<number>(0);
  const lastUtteranceStartMsRef = useRef<number>(0);
  const firstInterimRecordedRef = useRef(false);

  const interimSeqRef = useRef(0);
  const interimDebounceRef = useRef<number | null>(null);
  const interimAbortRef = useRef<AbortController | null>(null);
  const lastInterimTranslatedRef = useRef('');

  const finalQueueRef = useRef<Array<{ text: string; startSec: number; endSec: number; sttMs: number }>>([]);
  const isDrainingQueueRef = useRef(false);
  const segmentCounterRef = useRef(0);
  const lastFinalChunkRef = useRef('');
  const pendingDrainResolversRef = useRef<Array<() => void>>([]);

  const shortLang = sourceLanguage.split('-')[0] || 'en';

  const drainFinalQueue = useCallback(async () => {
    if (isDrainingQueueRef.current) return;
    isDrainingQueueRef.current = true;
    try {
      while (finalQueueRef.current.length > 0) {
        const item = finalQueueRef.current.shift()!;
        setState((prev) => ({ ...prev, translationStatus: 'translating' }));
        const t0 = performance.now();
        try {
          const res = await translateLiveText({
            text: item.text,
            source_language: shortLang,
            target_language: targetLanguage,
            is_final: true,
            grammar_correction: grammarCorrection,
          });
          const xlateMs = Math.round(res.processing_time_ms || performance.now() - t0);
          const e2eMs = Math.round(item.sttMs + (performance.now() - t0));
          segmentCounterRef.current += 1;
          const seg: Segment = {
            segment_index: segmentCounterRef.current,
            start_time: item.startSec,
            end_time: item.endSec,
            detected_language: res.detected_language || shortLang,
            language_probability: null,
            original_text: item.text,
            english_text: res.english_text,
            is_final: true,
            validation_status: res.validation_status,
          };
          setState((prev) => ({
            ...prev,
            finalText: `${prev.finalText} ${res.english_text}`.trim(),
            partialText: '',
            segments: [...prev.segments, seg],
            detectedLanguages: prev.detectedLanguages.includes(seg.detected_language)
              ? prev.detectedLanguages
              : [...prev.detectedLanguages, seg.detected_language],
            translationStatus: 'completed',
            translatorEngine: res.translator_engine,
            metrics: {
              ...prev.metrics,
              sttMs: item.sttMs,
              translationMs: xlateMs,
              endToEndMs: e2eMs,
            },
          }));
        } catch {
          setState((prev) => ({
            ...prev,
            translationStatus: 'error',
            error: 'Local translation request failed. Please check that the backend is running.',
          }));
        }
      }
    } finally {
      isDrainingQueueRef.current = false;
      const resolvers = pendingDrainResolversRef.current.splice(0);
      resolvers.forEach((r) => r());
    }
  }, [grammarCorrection, shortLang, targetLanguage]);

  const scheduleInterimTranslation = useCallback(
    (interimText: string) => {
      const cleaned = interimText.trim();
      if (!cleaned || cleaned === lastInterimTranslatedRef.current) return;

      if (interimDebounceRef.current !== null) {
        window.clearTimeout(interimDebounceRef.current);
      }

      interimDebounceRef.current = window.setTimeout(async () => {
        if (!wantListeningRef.current || isPausedRef.current) return;
        if (cleaned === lastInterimTranslatedRef.current) return;
        lastInterimTranslatedRef.current = cleaned;

        if (interimAbortRef.current) {
          interimAbortRef.current.abort();
        }
        const controller = new AbortController();
        interimAbortRef.current = controller;
        const seq = ++interimSeqRef.current;

        const t0 = performance.now();
        try {
          const res = await translateLiveText(
            {
              text: cleaned,
              source_language: shortLang,
              target_language: targetLanguage,
              is_final: false,
              grammar_correction: grammarCorrection,
              request_seq: seq,
            },
            controller.signal
          );
          if (seq !== interimSeqRef.current) return; // Discard stale response
          const xlateMs = Math.round(res.processing_time_ms || performance.now() - t0);
          setState((prev) => ({
            ...prev,
            partialText: res.english_text,
            translatorEngine: res.translator_engine,
            metrics: {
              ...prev.metrics,
              translationMs: xlateMs,
            },
          }));
        } catch {
          // Ignore aborted or transient interim errors
        }
      }, 350);
    },
    [grammarCorrection, shortLang, targetLanguage]
  );

  const startRecognition = useCallback((): boolean => {
    const Ctor = getSpeechRecognitionCtor();
    if (!Ctor) {
      setState((prev) => ({
        ...prev,
        isSupported: false,
        error: 'Instant Browser Mic is not supported in this browser. Use Chrome/Edge or switch to Local Offline Mode.',
        suggestOfflineFallback: true,
      }));
      return false;
    }

    if (recognitionRef.current) {
      try {
        recognitionRef.current.abort();
      } catch {
        // ignore
      }
      recognitionRef.current = null;
    }

    const rec = new Ctor();
    rec.continuous = true;
    rec.interimResults = true;
    rec.lang = sourceLanguage;
    rec.maxAlternatives = 1;
    recognitionRef.current = rec;

    wantListeningRef.current = true;
    isPausedRef.current = false;
    reconnectCountRef.current = 0;
    firstInterimRecordedRef.current = false;
    const now = performance.now();
    sessionStartMsRef.current = now;
    lastUtteranceStartMsRef.current = now;
    lastInterimTranslatedRef.current = '';

    setState((prev) => ({
      ...prev,
      isListening: true,
      isPaused: false,
      error: null,
      suggestOfflineFallback: false,
      translationStatus: 'listening',
    }));

    rec.onstart = () => {
      reconnectCountRef.current = 0;
    };

    rec.onresult = (event: SpeechRecognitionEventLike) => {
      const eventNow = performance.now();
      let interimCombined = '';

      for (let i = event.resultIndex; i < event.results.length; i++) {
        const result = event.results[i];
        const transcript = (result[0]?.transcript || '').trim();
        if (!transcript) continue;

        if (result.isFinal) {
          if (transcript === lastFinalChunkRef.current) continue;
          lastFinalChunkRef.current = transcript;

          const startSec = Number(
            Math.max(0, (lastUtteranceStartMsRef.current - sessionStartMsRef.current) / 1000).toFixed(2)
          );
          const endSec = Number(Math.max(startSec + 0.1, (eventNow - sessionStartMsRef.current) / 1000).toFixed(2));
          const sttMs = Math.round(eventNow - lastUtteranceStartMsRef.current);
          lastUtteranceStartMsRef.current = eventNow;
          lastInterimTranslatedRef.current = '';

          setState((prev) => ({
            ...prev,
            finalOriginalText: `${prev.finalOriginalText} ${transcript}`.trim(),
            partialOriginalText: '',
            detectedLanguages: prev.detectedLanguages.includes(shortLang)
              ? prev.detectedLanguages
              : [...prev.detectedLanguages, shortLang],
            metrics: { ...prev.metrics, sttMs },
          }));

          finalQueueRef.current.push({ text: transcript, startSec, endSec, sttMs });
          void drainFinalQueue();
        } else {
          interimCombined = `${interimCombined} ${transcript}`.trim();
        }
      }

      if (interimCombined) {
        const firstMs = !firstInterimRecordedRef.current
          ? Math.round(eventNow - sessionStartMsRef.current)
          : undefined;
        if (firstMs !== undefined) {
          firstInterimRecordedRef.current = true;
        }
        setState((prev) => ({
          ...prev,
          partialOriginalText: interimCombined,
          detectedLanguages: prev.detectedLanguages.includes(shortLang)
            ? prev.detectedLanguages
            : [...prev.detectedLanguages, shortLang],
          metrics: firstMs !== undefined ? { ...prev.metrics, firstInterimMs: firstMs } : prev.metrics,
        }));
        scheduleInterimTranslation(interimCombined);
      }
    };

    rec.onerror = (event: SpeechRecognitionErrorEventLike) => {
      const code = event.error;
      if (code === 'no-speech' || code === 'aborted') {
        return;
      }
      if (code === 'not-allowed' || code === 'service-not-allowed') {
        wantListeningRef.current = false;
        setState((prev) => ({
          ...prev,
          isListening: false,
          error: 'Microphone permission was denied. Please allow microphone access in your browser.',
          suggestOfflineFallback: true,
        }));
        return;
      }
      if (code === 'network') {
        wantListeningRef.current = false;
        setState((prev) => ({
          ...prev,
          isListening: false,
          error: 'Online speech recognition network error. You can switch to Local Offline Mode.',
          suggestOfflineFallback: true,
        }));
        return;
      }
      setState((prev) => ({
        ...prev,
        error: `Browser speech recognition error (${code}).`,
        suggestOfflineFallback: true,
      }));
    };

    rec.onend = () => {
      if (wantListeningRef.current && !isPausedRef.current) {
        if (reconnectCountRef.current < 3) {
          reconnectCountRef.current += 1;
          try {
            rec.start();
            return;
          } catch {
            // Fall through to stopped state
          }
        }
        wantListeningRef.current = false;
        setState((prev) => ({
          ...prev,
          isListening: false,
          error: 'Instant Browser Mic disconnected. Switch to Local Offline Mode or click Start again.',
          suggestOfflineFallback: true,
        }));
      } else {
        setState((prev) => ({ ...prev, isListening: false }));
      }
    };

    try {
      rec.start();
      return true;
    } catch {
      wantListeningRef.current = false;
      setState((prev) => ({
        ...prev,
        isListening: false,
        error: 'Unable to start browser speech recognition.',
        suggestOfflineFallback: true,
      }));
      return false;
    }
  }, [drainFinalQueue, scheduleInterimTranslation, shortLang, sourceLanguage]);

  const pauseRecognition = useCallback(() => {
    isPausedRef.current = true;
    if (recognitionRef.current) {
      try {
        recognitionRef.current.stop();
      } catch {
        // ignore
      }
    }
    setState((prev) => ({ ...prev, isPaused: true, isListening: false, translationStatus: 'paused' }));
  }, []);

  const resumeRecognition = useCallback(() => {
    if (!wantListeningRef.current) return;
    isPausedRef.current = false;
    setState((prev) => ({ ...prev, isPaused: false, isListening: true, translationStatus: 'listening' }));
    try {
      recognitionRef.current?.start();
    } catch {
      startRecognition();
    }
  }, [startRecognition]);

  const stopAndAwaitCompletion = useCallback(async () => {
    wantListeningRef.current = false;
    isPausedRef.current = false;
    if (interimDebounceRef.current !== null) {
      window.clearTimeout(interimDebounceRef.current);
      interimDebounceRef.current = null;
    }
    if (interimAbortRef.current) {
      interimAbortRef.current.abort();
      interimAbortRef.current = null;
    }
    if (recognitionRef.current) {
      try {
        recognitionRef.current.stop();
      } catch {
        // ignore
      }
      recognitionRef.current = null;
    }

    // Wait for any queued final segments to finish translating
    if (isDrainingQueueRef.current || finalQueueRef.current.length > 0) {
      await new Promise<void>((resolve) => {
        pendingDrainResolversRef.current.push(resolve);
        void drainFinalQueue();
      });
    }

    setState((prev) => ({
      ...prev,
      isListening: false,
      isPaused: false,
      partialOriginalText: '',
      partialText: '',
      translationStatus: 'completed',
    }));
  }, [drainFinalQueue]);

  const cancelRecognition = useCallback(() => {
    wantListeningRef.current = false;
    isPausedRef.current = false;
    finalQueueRef.current = [];
    if (interimDebounceRef.current !== null) {
      window.clearTimeout(interimDebounceRef.current);
      interimDebounceRef.current = null;
    }
    if (interimAbortRef.current) {
      interimAbortRef.current.abort();
      interimAbortRef.current = null;
    }
    if (recognitionRef.current) {
      try {
        recognitionRef.current.abort();
      } catch {
        // ignore
      }
      recognitionRef.current = null;
    }
    setState((prev) => ({
      ...prev,
      isListening: false,
      isPaused: false,
      partialOriginalText: '',
      partialText: '',
      translationStatus: 'idle',
    }));
  }, []);

  const resetTranscript = useCallback(() => {
    lastFinalChunkRef.current = '';
    segmentCounterRef.current = 0;
    finalQueueRef.current = [];
    setState((prev) => ({
      ...prev,
      partialOriginalText: '',
      finalOriginalText: '',
      partialText: '',
      finalText: '',
      segments: [],
      detectedLanguages: [],
      translationStatus: 'idle',
      error: null,
      suggestOfflineFallback: false,
      metrics: {
        firstInterimMs: null,
        sttMs: null,
        translationMs: null,
        endToEndMs: null,
      },
    }));
  }, []);

  useEffect(() => {
    return () => {
      wantListeningRef.current = false;
      if (interimDebounceRef.current !== null) window.clearTimeout(interimDebounceRef.current);
      if (interimAbortRef.current) interimAbortRef.current.abort();
      if (recognitionRef.current) {
        try {
          recognitionRef.current.abort();
        } catch {
          // ignore
        }
      }
    };
  }, []);

  return {
    browserState: state,
    startRecognition,
    pauseRecognition,
    resumeRecognition,
    stopAndAwaitCompletion,
    cancelRecognition,
    resetTranscript,
  };
}
