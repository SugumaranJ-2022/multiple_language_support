import { useCallback, useEffect, useRef, useState } from 'react';
import type { Segment } from '../types';

export interface WsTranslationState {
  connected: boolean;
  sessionId: string | null;
  partialOriginalText: string;
  finalOriginalText: string;
  partialText: string;
  finalText: string;
  segments: Segment[];
  detectedLanguages: string[];
  processingStatus: string;
  translationStatus: string;
  queuedSeconds: number;
  translationBacklog: number;
  gapCount: number;
  uncertainSegments: number;
  error: string | null;
}

export interface StreamStartConfig {
  language_override?: string;
  target_language?: string;
  grammar_correction?: boolean;
  vad_enabled?: boolean;
  vad_threshold?: number;
  silence_duration_ms?: number;
  min_window_seconds?: number;
  window_seconds?: number;
  overlap_seconds?: number;
  enable_fallback?: boolean;
  beam_size?: number;
  enable_partials?: boolean;
}

export interface CompletedStreamResult {
  originalText: string;
  finalText: string;
  detectedLanguages: string[];
}

export function useWebSocketTranslation() {
  const [state, setState] = useState<WsTranslationState>({
    connected: false,
    sessionId: null,
    partialOriginalText: '',
    finalOriginalText: '',
    partialText: '',
    finalText: '',
    segments: [],
    detectedLanguages: [],
    processingStatus: 'idle',
    translationStatus: 'idle',
    queuedSeconds: 0,
    translationBacklog: 0,
    gapCount: 0,
    uncertainSegments: 0,
    error: null,
  });

  const wsRef = useRef<WebSocket | null>(null);
  const pingIntervalRef = useRef<number | null>(null);
  const seenTranscriptionIds = useRef<Set<string>>(new Set());
  const seenTranslationIds = useRef<Set<string>>(new Set());
  const latestPartialRevisionRef = useRef<{ segmentId: string; revision: number } | null>(null);
  const segmentIndexMapRef = useRef<Map<string, number>>(new Map());
  const completionResolverRef = useRef<((result: CompletedStreamResult) => void) | null>(null);
  const latestResultRef = useRef<CompletedStreamResult>({
    originalText: '',
    finalText: '',
    detectedLanguages: [],
  });

  const stopPing = useCallback(() => {
    if (pingIntervalRef.current !== null) {
      clearInterval(pingIntervalRef.current);
      pingIntervalRef.current = null;
    }
  }, []);

  const disconnect = useCallback(() => {
    stopPing();
    if (wsRef.current) {
      try {
        wsRef.current.close();
      } catch {
        // ignore
      }
      wsRef.current = null;
    }
    setState((prev) => ({ ...prev, connected: false }));
  }, [stopPing]);

  useEffect(() => {
    return () => {
      disconnect();
    };
  }, [disconnect]);

  const connectAndStart = useCallback(
    (config?: StreamStartConfig): Promise<boolean> => {
      return new Promise((resolve) => {
        disconnect();
        seenTranscriptionIds.current.clear();
        seenTranslationIds.current.clear();
        latestPartialRevisionRef.current = null;
        segmentIndexMapRef.current.clear();
        latestResultRef.current = { originalText: '', finalText: '', detectedLanguages: [] };
        setState({
          connected: false,
          sessionId: null,
          partialOriginalText: '',
          finalOriginalText: '',
          partialText: '',
          finalText: '',
          segments: [],
          detectedLanguages: [],
          processingStatus: 'connecting',
          translationStatus: 'standby',
          queuedSeconds: 0,
          translationBacklog: 0,
          gapCount: 0,
          uncertainSegments: 0,
          error: null,
        });

        const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        const wsUrl = `${protocol}//${window.location.host}/ws/translate`;
        const ws = new WebSocket(wsUrl);
        ws.binaryType = 'arraybuffer';
        wsRef.current = ws;

        let settled = false;

        ws.onopen = () => {
          setState((prev) => ({ ...prev, connected: true, error: null }));
          ws.send(
            JSON.stringify({
              type: 'start_session',
              language_override: config?.language_override === 'auto' ? null : config?.language_override,
              target_language: config?.target_language || 'en',
              grammar_correction: config?.grammar_correction ?? false,
              vad_enabled: config?.vad_enabled ?? true,
              vad_threshold: config?.vad_threshold ?? 0.30,
              silence_duration_ms: config?.silence_duration_ms ?? 500,
              min_window_seconds: config?.min_window_seconds ?? 1.5,
              window_seconds: config?.window_seconds ?? 12,
              overlap_seconds: config?.overlap_seconds ?? 2,
              enable_fallback: config?.enable_fallback ?? true,
              beam_size: config?.beam_size ?? 1,
              enable_partials: config?.enable_partials ?? true,
            })
          );

          pingIntervalRef.current = window.setInterval(() => {
            if (ws.readyState === WebSocket.OPEN) {
              ws.send(JSON.stringify({ type: 'ping' }));
            }
          }, 15000);

          if (!settled) {
            settled = true;
            resolve(true);
          }
        };

        ws.onmessage = (event) => {
          try {
            const msg = JSON.parse(event.data);
            switch (msg.type) {
              case 'session_started':
                setState((prev) => ({ ...prev, sessionId: msg.session_id }));
                break;
              case 'model_loading':
                setState((prev) => ({ ...prev, processingStatus: 'model_loading' }));
                break;
              case 'model_ready':
                setState((prev) => ({ ...prev, processingStatus: 'recording', translationStatus: 'ready' }));
                break;
              case 'processing_status':
                setState((prev) => ({
                  ...prev,
                  processingStatus: msg.status,
                  queuedSeconds: msg.queued_seconds ?? prev.queuedSeconds,
                }));
                break;
              case 'audio_ack':
              case 'queue_status':
                setState((prev) => ({
                  ...prev,
                  queuedSeconds: msg.queued_seconds ?? prev.queuedSeconds,
                  translationBacklog: msg.translation_backlog ?? prev.translationBacklog,
                  gapCount: msg.gap_count ?? prev.gapCount,
                }));
                break;
              case 'language_detected':
                setState((prev) => ({ ...prev, detectedLanguages: msg.detected_languages || [] }));
                break;

              case 'transcription_partial': {
                const segId = msg.segment_id as string;
                const rev = Number(msg.revision || 1);
                if (
                  latestPartialRevisionRef.current &&
                  latestPartialRevisionRef.current.segmentId === segId &&
                  rev < latestPartialRevisionRef.current.revision
                ) {
                  break;
                }
                latestPartialRevisionRef.current = { segmentId: segId, revision: rev };
                setState((prev) => ({
                  ...prev,
                  partialOriginalText: msg.original_text || '',
                  partialText: '', // Invalidate stale preliminary translation when source revises
                  detectedLanguages: msg.detected_languages || prev.detectedLanguages,
                  queuedSeconds: msg.queued_seconds ?? prev.queuedSeconds,
                  processingStatus: 'transcribing',
                  translationStatus: 'translating',
                }));
                break;
              }

              case 'transcription_final': {
                const segId = msg.segment_id as string;
                if (segId && seenTranscriptionIds.current.has(segId)) break;
                if (segId) seenTranscriptionIds.current.add(segId);
                latestPartialRevisionRef.current = null;
                setState((prev) => {
                  const nextOriginal = msg.full_final_original || prev.finalOriginalText;
                  const nextLangs = msg.detected_languages || prev.detectedLanguages;
                  latestResultRef.current = {
                    ...latestResultRef.current,
                    originalText: nextOriginal,
                    detectedLanguages: nextLangs,
                  };
                  const segIdx = prev.segments.length;
                  if (segId) segmentIndexMapRef.current.set(segId, segIdx);
                  return {
                    ...prev,
                    partialOriginalText: '',
                    finalOriginalText: nextOriginal,
                    detectedLanguages: nextLangs,
                    queuedSeconds: msg.queued_seconds ?? prev.queuedSeconds,
                    processingStatus: 'recording',
                    translationStatus: 'translating',
                    segments: [
                      ...prev.segments,
                      {
                        segment_index: segIdx,
                        start_time: msg.start_time ?? 0,
                        end_time: msg.end_time ?? 0,
                        detected_language: msg.detected_language || 'auto',
                        language_probability: msg.confidence ?? null,
                        original_text: msg.original_text || '',
                        english_text: '',
                        is_final: true,
                        validation_status: 'pending',
                      },
                    ],
                  };
                });
                break;
              }

              case 'translation_partial': {
                const segId = msg.segment_id as string;
                const rev = Number(msg.revision || 1);
                if (
                  latestPartialRevisionRef.current &&
                  latestPartialRevisionRef.current.segmentId === segId &&
                  rev < latestPartialRevisionRef.current.revision
                ) {
                  break;
                }
                setState((prev) => ({
                  ...prev,
                  partialText: msg.english_text || '',
                  translationStatus: 'translating',
                }));
                break;
              }

              case 'translation_final': {
                const segId = msg.segment_id as string;
                if (segId && seenTranslationIds.current.has(segId)) break;
                if (segId) seenTranslationIds.current.add(segId);
                setState((prev) => {
                  const nextEnglish = msg.full_final_english || prev.finalText;
                  const nextLangs = msg.detected_languages || prev.detectedLanguages;
                  latestResultRef.current = {
                    ...latestResultRef.current,
                    finalText: nextEnglish,
                    detectedLanguages: nextLangs,
                  };
                  const updatedSegs = [...prev.segments];
                  const idx = segId ? segmentIndexMapRef.current.get(segId) : undefined;
                  if (idx !== undefined && updatedSegs[idx]) {
                    updatedSegs[idx] = {
                      ...updatedSegs[idx],
                      english_text: msg.english_text || '',
                      validation_status: msg.validation_status || 'valid',
                    };
                  }
                  return {
                    ...prev,
                    partialText: '',
                    finalText: nextEnglish,
                    detectedLanguages: nextLangs,
                    translationStatus: 'ready',
                    segments: updatedSegs,
                  };
                });
                break;
              }

              case 'session_completed': {
                const completedOrig = msg.original_text || latestResultRef.current.originalText;
                const completedFinal = msg.english_text || latestResultRef.current.finalText;
                const completedLangs = msg.detected_languages || latestResultRef.current.detectedLanguages;
                latestResultRef.current = {
                  originalText: completedOrig,
                  finalText: completedFinal,
                  detectedLanguages: completedLangs,
                };
                setState((prev) => ({
                  ...prev,
                  partialOriginalText: '',
                  finalOriginalText: completedOrig || prev.finalOriginalText,
                  partialText: '',
                  finalText: completedFinal || prev.finalText,
                  detectedLanguages: completedLangs.length ? completedLangs : prev.detectedLanguages,
                  queuedSeconds: 0,
                  translationBacklog: 0,
                  gapCount: msg.gap_count ?? prev.gapCount,
                  uncertainSegments: msg.uncertain_segments ?? prev.uncertainSegments,
                  processingStatus: 'completed',
                  translationStatus: 'completed',
                }));
                completionResolverRef.current?.({
                  originalText: completedOrig,
                  finalText: completedFinal,
                  detectedLanguages: completedLangs,
                });
                completionResolverRef.current = null;
                break;
              }

              case 'session_cancelled':
                setState((prev) => ({
                  ...prev,
                  processingStatus: 'cancelled',
                  translationStatus: 'cancelled',
                  partialOriginalText: '',
                  partialText: '',
                  queuedSeconds: 0,
                }));
                completionResolverRef.current?.({ originalText: '', finalText: '', detectedLanguages: [] });
                completionResolverRef.current = null;
                break;

              case 'error':
                setState((prev) => ({ ...prev, error: msg.message || 'Streaming error occurred.' }));
                completionResolverRef.current?.(latestResultRef.current);
                completionResolverRef.current = null;
                break;
            }
          } catch {
            // ignore malformed JSON
          }
        };

        ws.onerror = () => {
          setState((prev) => ({
            ...prev,
            connected: false,
            error: 'Connection Error: The streaming connection was interrupted.',
          }));
          if (!settled) {
            settled = true;
            resolve(false);
          }
        };

        ws.onclose = () => {
          stopPing();
          setState((prev) => ({ ...prev, connected: false }));
          completionResolverRef.current?.(latestResultRef.current);
          completionResolverRef.current = null;
        };
      });
    },
    [disconnect, stopPing]
  );

  const sendPcmFrame = useCallback((buffer: ArrayBuffer) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(buffer);
    }
  }, []);

  const sendControl = useCallback((type: 'pause' | 'resume' | 'stop' | 'cancel') => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type }));
    }
  }, []);

  const stopAndAwaitCompletion = useCallback((timeoutMs = 90000): Promise<CompletedStreamResult> => {
    return new Promise((resolve) => {
      if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
        resolve(latestResultRef.current);
        return;
      }
      const timer = window.setTimeout(() => {
        completionResolverRef.current = null;
        resolve(latestResultRef.current);
      }, timeoutMs);
      completionResolverRef.current = (res) => {
        clearTimeout(timer);
        resolve(res);
      };
      wsRef.current.send(JSON.stringify({ type: 'stop' }));
    });
  }, []);

  const resetTranscript = useCallback(() => {
    seenTranscriptionIds.current.clear();
    seenTranslationIds.current.clear();
    latestPartialRevisionRef.current = null;
    segmentIndexMapRef.current.clear();
    latestResultRef.current = { originalText: '', finalText: '', detectedLanguages: [] };
    setState((prev) => ({
      ...prev,
      partialOriginalText: '',
      finalOriginalText: '',
      partialText: '',
      finalText: '',
      segments: [],
      detectedLanguages: [],
      queuedSeconds: 0,
      translationBacklog: 0,
      gapCount: 0,
      uncertainSegments: 0,
      error: null,
    }));
  }, []);

  return {
    wsState: state,
    connectAndStart,
    sendPcmFrame,
    sendControl,
    stopAndAwaitCompletion,
    disconnect,
    resetTranscript,
  };
}
