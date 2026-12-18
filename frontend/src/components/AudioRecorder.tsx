import { useEffect, useRef, useState } from 'react';
import { Mic, Pause, Play, Square, XCircle, Loader2, Wifi, WifiOff, AlertCircle, Upload } from 'lucide-react';
import type { RecognitionMode, RecordingState } from '../types';
import { AudioWaveform } from './AudioWaveform';
import { useMicrophone } from '../hooks/useMicrophone';

interface AudioRecorderProps {
  recordingState: RecordingState;
  onStateChange: (state: RecordingState) => void;
  recognitionMode?: RecognitionMode;
  noiseSuppression?: boolean;
  echoCancellation?: boolean;
  micSensitivity?: number;
  wsConnected?: boolean;
  processingStatus?: string;
  queuedSeconds?: number;
  onStartStream?: () => Promise<boolean>;
  onPcmFrame?: (buf: ArrayBuffer) => void;
  onPauseStream?: () => void;
  onResumeStream?: () => void;
  onStopStream?: (fallbackBlob: Blob | null) => Promise<void>;
  onCancelStream?: () => void;
  onUploadFile?: (file: File) => Promise<void>;
  isUploading?: boolean;
}

function formatDuration(seconds: number): string {
  const hrs = Math.floor(seconds / 3600);
  const mins = Math.floor((seconds % 3600) / 60);
  const secs = seconds % 60;
  if (hrs > 0) {
    return `${String(hrs).padStart(2, '0')}:${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
  }
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

export function AudioRecorder({
  recordingState,
  onStateChange,
  recognitionMode = 'offline',
  noiseSuppression = true,
  echoCancellation = true,
  micSensitivity = 1.0,
  wsConnected = false,
  processingStatus = 'idle',
  queuedSeconds = 0,
  onStartStream,
  onPcmFrame,
  onPauseStream,
  onResumeStream,
  onStopStream,
  onCancelStream,
  onUploadFile,
  isUploading = false,
}: AudioRecorderProps) {
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const timerRef = useRef<number | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const mic = useMicrophone({
    noiseSuppression,
    echoCancellation,
    micSensitivity,
    onPcmFrame,
  });

  useEffect(() => {
    if (recordingState === 'recording') {
      timerRef.current = window.setInterval(() => {
        setElapsedSeconds((prev) => prev + 1);
      }, 1000);
    } else {
      if (timerRef.current !== null) {
        clearInterval(timerRef.current);
        timerRef.current = null;
      }
    }
    return () => {
      if (timerRef.current !== null) {
        clearInterval(timerRef.current);
      }
    };
  }, [recordingState]);

  const handleStart = async () => {
    if (
      recordingState !== 'idle' &&
      recordingState !== 'completed' &&
      recordingState !== 'cancelled' &&
      recordingState !== 'error'
    ) {
      return;
    }
    setElapsedSeconds(0);
    if (recognitionMode === 'online_browser') {
      onStateChange('connecting');
      const ok = onStartStream ? await onStartStream() : false;
      onStateChange(ok ? 'recording' : 'error');
      return;
    }
    onStateChange('requesting_permission');
    const micOk = await mic.startCapture();
    if (!micOk) {
      onStateChange('error');
      return;
    }

    if (onStartStream) {
      onStateChange('connecting');
      const wsOk = await onStartStream();
      if (!wsOk) {
        mic.setError('Live streaming unavailable; audio will be translated when you press Stop.');
      }
    }
    onStateChange('recording');
  };

  const handlePause = () => {
    if (recordingState !== 'recording') return;
    if (recognitionMode !== 'online_browser') {
      mic.pauseCapture();
    }
    onPauseStream?.();
    onStateChange('paused');
  };

  const handleResume = () => {
    if (recordingState !== 'paused') return;
    if (recognitionMode !== 'online_browser') {
      mic.resumeCapture();
    }
    onResumeStream?.();
    onStateChange('recording');
  };

  const handleStop = async () => {
    if (recordingState !== 'recording' && recordingState !== 'paused') return;
    onStateChange('finalizing');
    const blob = recognitionMode === 'online_browser' ? null : await mic.stopCaptureAndGetBlob();
    if (onStopStream) {
      await onStopStream(blob);
    }
    onStateChange('completed');
  };

  const handleCancel = () => {
    if (recordingState !== 'recording' && recordingState !== 'paused' && recordingState !== 'connecting') {
      return;
    }
    if (recognitionMode !== 'online_browser') {
      mic.cancelCapture();
    }
    onCancelStream?.();
    setElapsedSeconds(0);
    onStateChange('cancelled');
  };

  const isActive = recordingState === 'recording' || recordingState === 'paused';
  const isBusy =
    recordingState === 'requesting_permission' ||
    recordingState === 'connecting' ||
    recordingState === 'model_loading' ||
    recordingState === 'processing' ||
    recordingState === 'finalizing';

  const displayStatus = (() => {
    if (recordingState === 'finalizing') return 'Finalizing Translation';
    if (recordingState === 'completed') return 'Translation Completed';
    if (recordingState === 'paused') return 'Paused';
    if (recordingState === 'error') return 'Connection Error';
    if (recordingState === 'connecting') return 'Connecting';
    if (recordingState === 'recording') {
      if (processingStatus === 'translating') return 'Translating';
      if (queuedSeconds > 2) return 'Processing Pending Audio';
      return mic.speechDetected ? 'Speech Detected' : 'Listening (No Speech Detected)';
    }
    return 'Ready to Listen';
  })();

  return (
    <div className="rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 p-5 shadow-sm space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <label htmlFor="mic-select" className="text-xs font-medium text-slate-600 dark:text-slate-300">
            Microphone:
          </label>
          <select
            id="mic-select"
            value={mic.selectedDeviceId}
            onChange={(e) => mic.setSelectedDeviceId(e.target.value)}
            disabled={isActive || isBusy}
            className="rounded-lg border border-slate-200 dark:border-slate-600 bg-slate-50 dark:bg-slate-900 px-2.5 py-1.5 text-xs max-w-[240px]"
          >
            <option value="default">System Default Microphone</option>
            {mic.devices.map((d) => (
              <option key={d.deviceId} value={d.deviceId}>
                {d.label}
              </option>
            ))}
          </select>
        </div>

        <div className="flex flex-wrap items-center gap-3 text-xs">
          {queuedSeconds > 0.5 && (
            <span className="rounded-full bg-amber-100 dark:bg-amber-900/40 px-2.5 py-0.5 font-medium text-amber-800 dark:text-amber-300">
              Backlog: {queuedSeconds.toFixed(1)}s
            </span>
          )}
          <span
            className={`inline-flex items-center gap-1 font-medium ${
              wsConnected ? 'text-emerald-600 dark:text-emerald-400' : 'text-slate-500 dark:text-slate-400'
            }`}
          >
            {wsConnected ? <Wifi className="w-3.5 h-3.5" /> : <WifiOff className="w-3.5 h-3.5" />}
            {wsConnected ? 'Live Stream Connected' : 'Stream Standby'}
          </span>
          <span className="font-mono text-sm font-semibold text-slate-800 dark:text-slate-100">
            {formatDuration(elapsedSeconds)}
          </span>
        </div>
      </div>

      <AudioWaveform
        bars={mic.waveformData}
        inputLevel={mic.inputLevel}
        isRecording={recordingState === 'recording' || recordingState === 'paused'}
        isPaused={recordingState === 'paused'}
      />

      {recordingState === 'finalizing' && (
        <div
          aria-live="polite"
          className="flex items-center gap-2 rounded-lg border border-indigo-200 dark:border-indigo-800 bg-indigo-50 dark:bg-indigo-950/40 px-3 py-2 text-xs font-medium text-indigo-800 dark:text-indigo-200"
        >
          <Loader2 className="w-4 h-4 animate-spin shrink-0" />
          <span>Finalizing your translation... Processing remaining audio ({queuedSeconds.toFixed(1)}s queued).</span>
        </div>
      )}

      {mic.isClipped && isActive && (
        <div className="flex items-center gap-2 rounded-lg border border-amber-300 dark:border-amber-700 bg-amber-50 dark:bg-amber-950/40 px-3 py-1.5 text-xs text-amber-800 dark:text-amber-200">
          <AlertCircle className="w-3.5 h-3.5 shrink-0" />
          <span>Audio clipping detected. Consider lowering Microphone Sensitivity in Settings.</span>
        </div>
      )}

      {mic.error && (
        <div
          role="alert"
          className="flex items-center gap-2 rounded-lg border border-amber-300 dark:border-amber-700 bg-amber-50 dark:bg-amber-950/40 px-3 py-2 text-xs text-amber-800 dark:text-amber-200"
        >
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{mic.error}</span>
        </div>
      )}

      <div className="flex flex-wrap items-center gap-2.5">
        {!isActive && (
          <>
            <button
              type="button"
              onClick={handleStart}
              disabled={isBusy || isUploading}
              className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm hover:bg-indigo-700 disabled:opacity-50"
            >
              {isBusy ? <Loader2 className="w-4 h-4 animate-spin" /> : <Mic className="w-4 h-4" />}
              {recordingState === 'finalizing' ? 'Finalizing...' : isBusy ? 'Preparing...' : 'Start Recording'}
            </button>
            {onUploadFile && (
              <>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".wav,.mp3,.m4a,.ogg,.flac,.webm,.aac,audio/*"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    e.target.value = '';
                    if (f) void onUploadFile(f);
                  }}
                />
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  disabled={isBusy || isUploading}
                  className="inline-flex items-center gap-2 rounded-xl border border-slate-300 dark:border-slate-600 bg-white dark:bg-slate-900 px-4 py-2.5 text-sm font-semibold text-slate-700 dark:text-slate-200 shadow-sm hover:bg-slate-50 dark:hover:bg-slate-800 disabled:opacity-50"
                >
                  {isUploading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Upload className="w-4 h-4" />}
                  {isUploading ? 'Analyzing File...' : 'Upload Audio File'}
                </button>
              </>
            )}
          </>
        )}

        {recordingState === 'recording' && (
          <button
            type="button"
            onClick={handlePause}
            className="inline-flex items-center gap-2 rounded-xl bg-amber-500 px-4 py-2.5 text-sm font-semibold text-white hover:bg-amber-600"
          >
            <Pause className="w-4 h-4" /> Pause
          </button>
        )}

        {recordingState === 'paused' && (
          <button
            type="button"
            onClick={handleResume}
            className="inline-flex items-center gap-2 rounded-xl bg-emerald-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-emerald-700"
          >
            <Play className="w-4 h-4" /> Resume
          </button>
        )}

        {isActive && (
          <>
            <button
              type="button"
              onClick={handleStop}
              className="inline-flex items-center gap-2 rounded-xl bg-slate-900 dark:bg-slate-100 px-4 py-2.5 text-sm font-semibold text-white dark:text-slate-900 hover:opacity-90"
            >
              <Square className="w-4 h-4" /> Stop &amp; Finalize
            </button>
            <button
              type="button"
              onClick={handleCancel}
              className="inline-flex items-center gap-2 rounded-xl border border-red-300 dark:border-red-700 px-4 py-2.5 text-sm font-semibold text-red-600 dark:text-red-400 hover:bg-red-50 dark:hover:bg-red-950/30"
            >
              <XCircle className="w-4 h-4" /> Cancel
            </button>
          </>
        )}

        <span className="ml-auto text-xs text-slate-500 dark:text-slate-400">
          Status: <strong>{displayStatus}</strong>
        </span>
      </div>
    </div>
  );
}
