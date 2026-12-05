import { useCallback, useEffect, useRef, useState } from 'react';

export interface AudioDeviceOption {
  deviceId: string;
  label: string;
}

export interface UseMicrophoneOptions {
  noiseSuppression?: boolean;
  echoCancellation?: boolean;
  micSensitivity?: number;
  onPcmFrame?: (pcmBuffer: ArrayBuffer) => void;
}

export function useMicrophone(options: UseMicrophoneOptions = {}) {
  const {
    noiseSuppression = true,
    echoCancellation = true,
    micSensitivity = 1.0,
    onPcmFrame,
  } = options;

  const [devices, setDevices] = useState<AudioDeviceOption[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>('default');
  const [permissionState, setPermissionState] = useState<'unknown' | 'granted' | 'denied'>('unknown');
  const [inputLevel, setInputLevel] = useState<number>(0);
  const [speechDetected, setSpeechDetected] = useState<boolean>(false);
  const [isClipped, setIsClipped] = useState<boolean>(false);
  const [waveformData, setWaveformData] = useState<number[]>(() => new Array(48).fill(0));
  const [error, setError] = useState<string | null>(null);

  const streamRef = useRef<MediaStream | null>(null);
  const audioContextRef = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const workletNodeRef = useRef<AudioWorkletNode | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const recordedChunksRef = useRef<Blob[]>([]);
  const rafRef = useRef<number | null>(null);
  const isPausedRef = useRef<boolean>(false);
  const flushResolverRef = useRef<(() => void) | null>(null);
  const onPcmFrameRef = useRef(onPcmFrame);
  onPcmFrameRef.current = onPcmFrame;

  const refreshDevices = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const list = await navigator.mediaDevices.enumerateDevices();
      const inputs = list
        .filter((d) => d.kind === 'audioinput')
        .map((d, i) => ({
          deviceId: d.deviceId,
          label: d.label || `Microphone ${i + 1}`,
        }));
      setDevices(inputs);
      if (inputs.length === 0) {
        setError('No microphone was detected.');
      }
    } catch {
      // Ignore enumeration errors before permission
    }
  }, []);

  useEffect(() => {
    refreshDevices();
    navigator.mediaDevices?.addEventListener?.('devicechange', refreshDevices);
    return () => {
      navigator.mediaDevices?.removeEventListener?.('devicechange', refreshDevices);
    };
  }, [refreshDevices]);

  useEffect(() => {
    if (workletNodeRef.current) {
      workletNodeRef.current.port.postMessage({ type: 'set_gain', gain: micSensitivity });
    }
  }, [micSensitivity]);

  const stopMetering = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    setInputLevel(0);
    setSpeechDetected(false);
    setIsClipped(false);
    setWaveformData(new Array(48).fill(0));
  }, []);

  const releaseResources = useCallback(() => {
    stopMetering();
    isPausedRef.current = false;
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
      try {
        mediaRecorderRef.current.stop();
      } catch {
        // ignore
      }
    }
    mediaRecorderRef.current = null;

    if (workletNodeRef.current) {
      try {
        workletNodeRef.current.disconnect();
      } catch {
        // ignore
      }
      workletNodeRef.current = null;
    }

    if (audioContextRef.current) {
      audioContextRef.current.close().catch(() => {});
      audioContextRef.current = null;
    }
    analyserRef.current = null;

    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
  }, [stopMetering]);

  useEffect(() => {
    return () => {
      releaseResources();
    };
  }, [releaseResources]);

  const startCapture = useCallback(async (): Promise<boolean> => {
    setError(null);
    isPausedRef.current = false;
    recordedChunksRef.current = [];

    if (!navigator.mediaDevices?.getUserMedia) {
      setError('Microphone capture is not supported in this browser or context.');
      return false;
    }

    try {
      const constraints: MediaStreamConstraints = {
        audio: {
          deviceId: selectedDeviceId && selectedDeviceId !== 'default' ? { exact: selectedDeviceId } : undefined,
          echoCancellation,
          noiseSuppression,
          autoGainControl: true,
          channelCount: 1,
        },
      };

      const stream = await navigator.mediaDevices.getUserMedia(constraints);
      streamRef.current = stream;
      setPermissionState('granted');
      await refreshDevices();

      const track = stream.getAudioTracks()[0];
      if (track) {
        track.onended = () => {
          setError('The microphone was disconnected during recording.');
          releaseResources();
        };
      }

      const audioCtx = new AudioContext();
      audioContextRef.current = audioCtx;
      if (audioCtx.state === 'suspended') {
        await audioCtx.resume();
      }

      // Recover from unexpected browser AudioContext suspension during active capture
      audioCtx.onstatechange = () => {
        if (audioCtx.state === 'suspended' && !isPausedRef.current && streamRef.current) {
          audioCtx.resume().catch(() => {});
        }
      };

      const source = audioCtx.createMediaStreamSource(stream);
      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 128;
      source.connect(analyser);
      analyserRef.current = analyser;

      if (audioCtx.audioWorklet && onPcmFrameRef.current) {
        try {
          await audioCtx.audioWorklet.addModule('/pcm-processor.js');
          const workletNode = new AudioWorkletNode(audioCtx, 'pcm-processor');
          workletNode.port.postMessage({ type: 'set_gain', gain: micSensitivity });
          workletNode.port.onmessage = (evt) => {
            const msg = evt.data;
            if (msg && msg.type === 'pcm_frame' && msg.buffer instanceof ArrayBuffer) {
              if (msg.clipped) setIsClipped(true);
              onPcmFrameRef.current?.(msg.buffer);
            } else if (msg && msg.type === 'flushed') {
              flushResolverRef.current?.();
              flushResolverRef.current = null;
            } else if (msg instanceof ArrayBuffer) {
              onPcmFrameRef.current?.(msg);
            }
          };
          source.connect(workletNode);
          workletNodeRef.current = workletNode;
        } catch {
          // MediaRecorder fallback remains active
        }
      }

      if (typeof MediaRecorder !== 'undefined') {
        const mimeType = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')
          ? 'audio/webm;codecs=opus'
          : MediaRecorder.isTypeSupported('audio/webm')
            ? 'audio/webm'
            : '';
        const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
        recorder.ondataavailable = (e) => {
          if (e.data && e.data.size > 0) {
            recordedChunksRef.current.push(e.data);
          }
        };
        recorder.start(500);
        mediaRecorderRef.current = recorder;
      }

      const freqBuffer = new Uint8Array(analyser.frequencyBinCount);
      const timeBuffer = new Uint8Array(analyser.fftSize);
      const tick = () => {
        if (!analyserRef.current) return;
        analyserRef.current.getByteFrequencyData(freqBuffer);
        analyserRef.current.getByteTimeDomainData(timeBuffer);

        let sumSq = 0;
        for (let i = 0; i < timeBuffer.length; i++) {
          const v = (timeBuffer[i] - 128) / 128;
          sumSq += v * v;
        }
        const rms = Math.sqrt(sumSq / timeBuffer.length);
        const level = Math.min(100, Math.round(rms * 260));
        setInputLevel(level);
        setSpeechDetected(level >= 4);

        const bars: number[] = [];
        const step = Math.max(1, Math.floor(freqBuffer.length / 48));
        for (let i = 0; i < 48; i++) {
          const val = freqBuffer[Math.min(i * step, freqBuffer.length - 1)] || 0;
          bars.push(Math.round((val / 255) * 100));
        }
        setWaveformData(bars);
        rafRef.current = requestAnimationFrame(tick);
      };
      rafRef.current = requestAnimationFrame(tick);
      return true;
    } catch (err: unknown) {
      const domErr = err as DOMException;
      if (domErr?.name === 'NotAllowedError' || domErr?.name === 'PermissionDeniedError') {
        setPermissionState('denied');
        setError('Microphone permission was denied.');
      } else if (domErr?.name === 'NotFoundError' || domErr?.name === 'DevicesNotFoundError') {
        setError('No microphone was detected.');
      } else {
        setError('Unable to access the selected microphone.');
      }
      releaseResources();
      return false;
    }
  }, [echoCancellation, micSensitivity, noiseSuppression, refreshDevices, releaseResources, selectedDeviceId]);

  const pauseCapture = useCallback(() => {
    isPausedRef.current = true;
    if (mediaRecorderRef.current?.state === 'recording') {
      mediaRecorderRef.current.pause();
    }
    if (audioContextRef.current?.state === 'running') {
      audioContextRef.current.suspend().catch(() => {});
    }
  }, []);

  const resumeCapture = useCallback(() => {
    isPausedRef.current = false;
    if (mediaRecorderRef.current?.state === 'paused') {
      mediaRecorderRef.current.resume();
    }
    if (audioContextRef.current?.state === 'suspended') {
      audioContextRef.current.resume().catch(() => {});
    }
  }, []);

  const flushWorklet = useCallback((): Promise<void> => {
    return new Promise((resolve) => {
      if (!workletNodeRef.current) {
        resolve();
        return;
      }
      const timer = window.setTimeout(() => {
        flushResolverRef.current = null;
        resolve();
      }, 400);
      flushResolverRef.current = () => {
        clearTimeout(timer);
        resolve();
      };
      workletNodeRef.current.port.postMessage({ type: 'flush' });
    });
  }, []);

  const stopCaptureAndGetBlob = useCallback(async (): Promise<Blob | null> => {
    await flushWorklet();

    const recorder = mediaRecorderRef.current;
    if (!recorder || recorder.state === 'inactive') {
      releaseResources();
      return recordedChunksRef.current.length > 0
        ? new Blob(recordedChunksRef.current, { type: 'audio/webm' })
        : null;
    }

    const blob = await new Promise<Blob | null>((resolve) => {
      recorder.onstop = () => {
        const result =
          recordedChunksRef.current.length > 0
            ? new Blob(recordedChunksRef.current, { type: recorder.mimeType || 'audio/webm' })
            : null;
        resolve(result);
      };
      try {
        recorder.stop();
      } catch {
        resolve(null);
      }
    });

    releaseResources();
    return blob;
  }, [flushWorklet, releaseResources]);

  const cancelCapture = useCallback(() => {
    recordedChunksRef.current = [];
    releaseResources();
  }, [releaseResources]);

  return {
    devices,
    selectedDeviceId,
    setSelectedDeviceId,
    permissionState,
    inputLevel,
    speechDetected,
    isClipped,
    waveformData,
    error,
    setError,
    refreshDevices,
    startCapture,
    pauseCapture,
    resumeCapture,
    stopCaptureAndGetBlob,
    cancelCapture,
  };
}
