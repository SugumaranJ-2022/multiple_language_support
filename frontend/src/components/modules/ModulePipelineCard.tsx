import { useRef, useState } from 'react';
import {
  Mic,
  Square,
  Upload,
  Copy,
  Download,
  Check,
  Loader2,
  Sparkles,
  Trash2,
  BookmarkPlus,
  Volume2,
} from 'lucide-react';
import {
  processModuleAudio,
  saveHistorySession,
  type ModuleEndpointKey,
  type ModuleProcessResult,
} from '../../services/api';

interface ModulePipelineCardProps {
  moduleKey: ModuleEndpointKey;
  title: string;
  subtitle: string;
  badgeText: string;
  accentClass: string;
}

export function ModulePipelineCard({
  moduleKey,
  title,
  subtitle,
  badgeText,
  accentClass,
}: ModulePipelineCardProps) {
  const [recording, setRecording] = useState(false);
  const [processing, setProcessing] = useState(false);
  const [saving, setSaving] = useState(false);
  const [savedId, setSavedId] = useState<string | null>(null);
  const [lastSourceType, setLastSourceType] = useState<'microphone' | 'upload'>('microphone');
  const [result, setResult] = useState<ModuleProcessResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [copiedSource, setCopiedSource] = useState(false);
  const [copied, setCopied] = useState(false);

  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<BlobPart[]>([]);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const runAudio = async (blob: Blob, filename: string, sourceType: 'microphone' | 'upload') => {
    setProcessing(true);
    setError(null);
    setSavedId(null);
    setLastSourceType(sourceType);
    try {
      const res = await processModuleAudio(moduleKey, blob, filename);
      setResult(res);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Processing failed.';
      setError(msg);
    } finally {
      setProcessing(false);
    }
  };

  const handleToggleMic = async () => {
    if (recording && recorderRef.current) {
      recorderRef.current.stop();
      setRecording(false);
      return;
    }

    setError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mr = new MediaRecorder(stream);
      chunksRef.current = [];
      mr.ondataavailable = (ev) => {
        if (ev.data.size > 0) chunksRef.current.push(ev.data);
      };
      mr.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(chunksRef.current, { type: mr.mimeType || 'audio/webm' });
        await runAudio(blob, 'mic_recording.webm', 'microphone');
      };
      recorderRef.current = mr;
      mr.start();
      setRecording(true);
    } catch {
      setError('Microphone permission denied or unavailable.');
    }
  };

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    await runAudio(file, file.name, 'upload');
    e.target.value = '';
  };

  const handleCopySource = async () => {
    if (!result?.source_text) return;
    await navigator.clipboard.writeText(result.source_text);
    setCopiedSource(true);
    setTimeout(() => setCopiedSource(false), 1500);
  };

  const handleCopy = async () => {
    if (!result?.english_text) return;
    await navigator.clipboard.writeText(result.english_text);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  const handleSpeak = () => {
    if (!result?.english_text || typeof window === 'undefined' || !('speechSynthesis' in window)) return;
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(result.english_text);
    utter.lang = 'en-US';
    window.speechSynthesis.speak(utter);
  };

  const handleClear = () => {
    setResult(null);
    setError(null);
    setSavedId(null);
    setCopied(false);
    setCopiedSource(false);
  };

  const handleSave = async () => {
    if (!result?.english_text || saving) return;
    setSaving(true);
    setError(null);
    try {
      const saved = await saveHistorySession({
        title: `${title} (${new Date().toLocaleTimeString()})`,
        source_type: lastSourceType,
        detected_languages: [result.detected_language || 'unknown'],
        original_source_text: result.source_text,
        original_english_text: result.english_text,
        audio_duration_seconds: 0,
        processing_time_ms: result.total_duration_ms,
        model_name: result.selected_model,
        model_device: 'cpu',
        processing_status: result.processing_status,
      });
      setSavedId(saved.id);
    } catch {
      setError('Unable to save conversation to history.');
    } finally {
      setSaving(false);
    }
  };

  const handleDownload = () => {
    if (!result?.english_text) return;
    const blob = new Blob([result.english_text], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${moduleKey}-english-output.txt`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <section className="rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 p-5 space-y-4 shadow-sm">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h2 className="text-base font-bold text-slate-900 dark:text-slate-100 flex items-center gap-2">
            {moduleKey === 'auto-best' && <Sparkles className="w-4 h-4 text-amber-500" />}
            {title}
          </h2>
          <p className="text-xs text-slate-600 dark:text-slate-400 mt-0.5">{subtitle}</p>
        </div>
        <span className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${accentClass}`}>
          {badgeText}
        </span>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          onClick={handleToggleMic}
          disabled={processing}
          className={`inline-flex items-center gap-1.5 rounded-xl px-3.5 py-2 text-xs font-semibold text-white transition-colors ${
            recording ? 'bg-red-600 hover:bg-red-700' : 'bg-indigo-600 hover:bg-indigo-700'
          } disabled:opacity-50`}
        >
          {recording ? <Square className="w-3.5 h-3.5" /> : <Mic className="w-3.5 h-3.5" />}
          {recording ? 'Stop & Translate' : 'Record Mic'}
        </button>

        <input
          ref={fileInputRef}
          type="file"
          accept=".wav,.mp3,.webm,.m4a,.ogg,.flac"
          onChange={handleFileChange}
          className="hidden"
        />
        <button
          type="button"
          onClick={() => fileInputRef.current?.click()}
          disabled={processing || recording}
          className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 dark:border-slate-600 px-3.5 py-2 text-xs font-semibold text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-700 disabled:opacity-50"
        >
          <Upload className="w-3.5 h-3.5" />
          Upload Audio
        </button>

        {(result || error) && (
          <button
            type="button"
            onClick={handleClear}
            disabled={processing || recording}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 dark:border-slate-600 px-3 py-2 text-xs font-semibold text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-700 disabled:opacity-50"
          >
            <Trash2 className="w-3.5 h-3.5" />
            Clear
          </button>
        )}

        {result?.english_text && (
          <button
            type="button"
            onClick={handleSave}
            disabled={saving || Boolean(savedId)}
            className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-300 dark:border-emerald-700 bg-emerald-50 dark:bg-emerald-950/40 px-3 py-2 text-xs font-semibold text-emerald-700 dark:text-emerald-300 hover:bg-emerald-100 dark:hover:bg-emerald-900/50 disabled:opacity-60"
          >
            {savedId ? <Check className="w-3.5 h-3.5" /> : <BookmarkPlus className="w-3.5 h-3.5" />}
            {savedId ? 'Saved' : saving ? 'Saving...' : 'Save Conversation'}
          </button>
        )}

        {processing && (
          <span className="inline-flex items-center gap-1.5 text-xs text-indigo-600 dark:text-indigo-400 font-medium">
            <Loader2 className="w-3.5 h-3.5 animate-spin" />
            Processing with NLLB-200 (English only)...
          </span>
        )}
      </div>

      {error && (
        <div className="rounded-xl border border-red-300 dark:border-red-800 bg-red-50 dark:bg-red-950/40 px-3 py-2 text-xs text-red-700 dark:text-red-300">
          {error}
        </div>
      )}

      <div className="rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-900/70 p-3.5 space-y-3">
        {/* Spoken Input Text (Original Language) */}
        <div className="space-y-1">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
              Spoken Input Text ({result ? result.detected_language : 'Original Language'})
            </span>
            {result?.source_text && (
              <button
                type="button"
                onClick={handleCopySource}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 dark:border-slate-700 px-2 py-0.5 text-[11px] font-medium hover:bg-slate-200/60 dark:hover:bg-slate-800"
              >
                {copiedSource ? <Check className="w-3 h-3 text-emerald-500" /> : <Copy className="w-3 h-3" />}
                {copiedSource ? 'Copied' : 'Copy'}
              </button>
            )}
          </div>
          <p className="text-sm text-slate-700 dark:text-slate-300 min-h-[2.25rem] whitespace-pre-wrap rounded-lg border border-slate-200/80 dark:border-slate-800 bg-white/70 dark:bg-slate-950/40 px-2.5 py-2">
            {result
              ? result.source_text ||
                (result.processing_status === 'no_speech'
                  ? 'No speech detected in audio.'
                  : 'No transcript captured.')
              : 'Your spoken or uploaded speech transcript will appear here in its original language.'}
          </p>
        </div>

        {/* Final Translated Output (NLLB-200 English Only) */}
        <div className="space-y-1 pt-1 border-t border-slate-200 dark:border-slate-800">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] font-semibold uppercase tracking-wide text-indigo-600 dark:text-indigo-400">
              NLLB-200 Distilled English Output (English Only)
            </span>
            {result?.english_text && (
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={handleSpeak}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-200 dark:border-slate-700 px-2 py-1 text-[11px] font-medium hover:bg-slate-200/60 dark:hover:bg-slate-800"
                >
                  <Volume2 className="w-3 h-3" />
                  Speak
                </button>
                <button
                  type="button"
                  onClick={handleCopy}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-200 dark:border-slate-700 px-2 py-1 text-[11px] font-medium hover:bg-slate-200/60 dark:hover:bg-slate-800"
                >
                  {copied ? <Check className="w-3 h-3 text-emerald-500" /> : <Copy className="w-3 h-3" />}
                  {copied ? 'Copied' : 'Copy'}
                </button>
                <button
                  type="button"
                  onClick={handleDownload}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-200 dark:border-slate-700 px-2 py-1 text-[11px] font-medium hover:bg-slate-200/60 dark:hover:bg-slate-800"
                >
                  <Download className="w-3 h-3" />
                  TXT
                </button>
              </div>
            )}
          </div>

          <p className="text-sm font-medium text-slate-900 dark:text-slate-100 min-h-[2.75rem] whitespace-pre-wrap rounded-lg border border-slate-200/80 dark:border-slate-800 bg-white dark:bg-slate-950/60 px-2.5 py-2">
            {result
              ? result.english_text ||
                (result.processing_status === 'no_speech'
                  ? 'No speech detected in audio.'
                  : 'Translation unavailable.')
              : 'Final translated English output will appear here.'}
          </p>
        </div>

        {result && (
          <div className="pt-2 border-t border-slate-200 dark:border-slate-800 flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-slate-500 dark:text-slate-400">
            <span>
              Selected: <strong>Whisper {result.selected_model.toUpperCase()}</strong>
            </span>
            <span>
              Detected Lang: <strong>{result.detected_language}</strong>
            </span>
            <span>
              Quality: <strong>{result.quality_score}</strong> ({result.quality_classification})
            </span>
            <span>
              Total: <strong>{result.total_duration_ms} ms</strong>
            </span>
          </div>
        )}

        {result?.model_comparison && result.model_comparison.length > 0 && (
          <div className="pt-2 border-t border-slate-200 dark:border-slate-800">
            <div className="text-[11px] font-semibold text-slate-600 dark:text-slate-300 mb-1">
              3-Model Comparison (Tiny vs Base vs Small)
            </div>
            <div className="grid grid-cols-3 gap-2 text-[11px]">
              {result.model_comparison.map((row) => (
                <div
                  key={row.model}
                  className={`rounded-lg border p-2 ${
                    row.model === result.selected_model
                      ? 'border-indigo-400 bg-indigo-50/70 dark:bg-indigo-950/40'
                      : 'border-slate-200 dark:border-slate-700'
                  }`}
                >
                  <div className="font-semibold uppercase">
                    {row.model} {row.model === result.selected_model ? '★' : ''}
                  </div>
                  <div>Score: {row.quality_score}</div>
                  <div>{row.transcription_ms} ms</div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
