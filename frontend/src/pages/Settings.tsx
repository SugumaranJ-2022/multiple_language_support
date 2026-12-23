import { useEffect, useState } from 'react';
import { Save, RotateCcw, Loader2, CheckCircle2, Mic, Square } from 'lucide-react';
import {
  fetchModels,
  fetchModelStatus,
  fetchSettings,
  loadModel,
  updateSettings,
} from '../services/api';
import { useTheme } from '../context/ThemeContext';
import { useMicrophone } from '../hooks/useMicrophone';
import { AudioWaveform } from '../components/AudioWaveform';
import type { AppSettings, ModelCatalogItem, ModelPreset, ModelStatus, WhisperModelId } from '../types';

const PRESET_TO_MODEL: Record<ModelPreset, WhisperModelId> = {
  fast: 'base',
  balanced: 'small',
  high_accuracy: 'medium',
  maximum_accuracy: 'large-v3',
};

const DEFAULT_SETTINGS: AppSettings = {
  selected_model: 'small',
  model_preset: 'balanced',
  preferred_device: 'auto',
  auto_language_detection: true,
  language_override: 'auto',
  mic_sensitivity: 1.0,
  noise_suppression: true,
  echo_cancellation: true,
  grammar_correction: false,
  vad_enabled: true,
  vad_threshold: 0.45,
  silence_duration_ms: 900,
  enable_fallback_translation: true,
  stream_window_seconds: 12,
  stream_overlap_seconds: 2,
  save_history: false,
  save_audio: false,
  theme: 'system',
};

export function Settings() {
  const [form, setForm] = useState<AppSettings>(DEFAULT_SETTINGS);
  const [catalog, setCatalog] = useState<ModelCatalogItem[]>([]);
  const [modelStatus, setModelStatus] = useState<ModelStatus | null>(null);
  const [saving, setSaving] = useState(false);
  const [switchingModel, setSwitchingModel] = useState(false);
  const [testingMic, setTestingMic] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const { setTheme } = useTheme();

  const micTest = useMicrophone({
    noiseSuppression: form.noise_suppression,
    echoCancellation: form.echo_cancellation,
    micSensitivity: form.mic_sensitivity,
  });

  useEffect(() => {
    fetchSettings().then(setForm).catch(() => {});
    fetchModels().then((d) => setCatalog(d.models)).catch(() => {});
    fetchModelStatus().then(setModelStatus).catch(() => {});
  }, []);

  const handlePresetChange = (preset: ModelPreset) => {
    setForm({
      ...form,
      model_preset: preset,
      selected_model: PRESET_TO_MODEL[preset],
    });
  };

  const handleSave = async () => {
    setSaving(true);
    setNotice(null);
    try {
      const updated = await updateSettings(form);
      setForm(updated);
      setTheme(updated.theme);
      setNotice('Settings saved.');
    } finally {
      setSaving(false);
    }
  };

  const handleLoadSelectedModel = async () => {
    setSwitchingModel(true);
    setNotice(null);
    try {
      const status = await loadModel(form.selected_model, form.preferred_device);
      setModelStatus(status);
      setNotice(`Whisper ${status.model_name} loaded on ${status.device.toUpperCase()}.`);
    } catch {
      setNotice('Unable to load the selected model. Check available RAM/disk or network.');
    } finally {
      setSwitchingModel(false);
    }
  };

  const handleToggleMicTest = async () => {
    if (testingMic) {
      micTest.cancelCapture();
      setTestingMic(false);
    } else {
      const ok = await micTest.startCapture();
      if (ok) setTestingMic(true);
    }
  };

  const handleReset = async () => {
    setForm(DEFAULT_SETTINGS);
    const updated = await updateSettings(DEFAULT_SETTINGS);
    setTheme(updated.theme);
    setNotice('Settings reset to defaults.');
  };

  return (
    <div className="space-y-6 max-w-3xl">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">Settings</h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Configure AI model presets, microphone sensitivity, VAD segmentation, fallback translation, and privacy.
        </p>
      </div>

      {notice && (
        <div className="flex items-center gap-2 rounded-xl border border-emerald-300 dark:border-emerald-800 bg-emerald-50 dark:bg-emerald-950/40 px-4 py-3 text-sm text-emerald-700 dark:text-emerald-300">
          <CheckCircle2 className="w-4 h-4 shrink-0" />
          <span>{notice}</span>
        </div>
      )}

      <section className="rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 p-5 space-y-4">
        <h2 className="text-base font-semibold">AI Model &amp; Hardware</h2>
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
          <div>
            <label htmlFor="preset-select" className="block text-xs font-medium mb-1">
              Performance Preset
            </label>
            <select
              id="preset-select"
              value={form.model_preset}
              onChange={(e) => handlePresetChange(e.target.value as ModelPreset)}
              className="w-full rounded-xl border border-slate-200 dark:border-slate-600 bg-slate-50 dark:bg-slate-900 px-3 py-2 text-sm"
            >
              <option value="fast">Fast Mode (Base)</option>
              <option value="balanced">Balanced Mode (Small)</option>
              <option value="high_accuracy">High Accuracy (Medium)</option>
              <option value="maximum_accuracy">Maximum Accuracy (Large V3)</option>
            </select>
          </div>

          <div>
            <label htmlFor="model-select" className="block text-xs font-medium mb-1">
              Whisper Model
            </label>
            <select
              id="model-select"
              value={form.selected_model}
              onChange={(e) => setForm({ ...form, selected_model: e.target.value as WhisperModelId })}
              className="w-full rounded-xl border border-slate-200 dark:border-slate-600 bg-slate-50 dark:bg-slate-900 px-3 py-2 text-sm"
            >
              {catalog.length > 0 ? (
                catalog.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name} (~{m.approx_size_mb} MB)
                  </option>
                ))
              ) : (
                <>
                  <option value="tiny">Whisper Tiny</option>
                  <option value="base">Whisper Base</option>
                  <option value="small">Whisper Small</option>
                  <option value="medium">Whisper Medium</option>
                  <option value="large-v3">Whisper Large V3</option>
                </>
              )}
            </select>
          </div>

          <div>
            <label htmlFor="device-select" className="block text-xs font-medium mb-1">
              Compute Device
            </label>
            <select
              id="device-select"
              value={form.preferred_device}
              onChange={(e) =>
                setForm({ ...form, preferred_device: e.target.value as 'auto' | 'cpu' | 'cuda' })
              }
              className="w-full rounded-xl border border-slate-200 dark:border-slate-600 bg-slate-50 dark:bg-slate-900 px-3 py-2 text-sm"
            >
              <option value="auto">Auto (GPU if available, else CPU INT8)</option>
              <option value="cpu">CPU (INT8)</option>
              <option value="cuda">NVIDIA CUDA GPU</option>
            </select>
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 pt-1 text-xs text-slate-500">
          <span>
            Active: <strong>{modelStatus?.model_name || form.selected_model}</strong>
            {modelStatus?.active_model_size_mb ? ` (${modelStatus.active_model_size_mb} MB)` : ''} | Engine:{' '}
            <strong>{modelStatus?.engine || 'faster_whisper'}</strong> | Status:{' '}
            <strong>{modelStatus?.state || 'unloaded'}</strong> | CUDA:{' '}
            <strong>{modelStatus?.cuda_available ? 'Yes' : 'No (CPU)'}</strong>
          </span>
          <button
            type="button"
            onClick={handleLoadSelectedModel}
            disabled={switchingModel}
            className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-300 dark:border-indigo-700 px-3 py-1.5 text-xs font-semibold text-indigo-600 dark:text-indigo-300 hover:bg-indigo-50 dark:hover:bg-indigo-950/40"
          >
            {switchingModel && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
            {switchingModel ? 'Loading Model...' : 'Load / Warm Up Model'}
          </button>
        </div>
      </section>

      <section className="rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 p-5 space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="text-base font-semibold">Microphone &amp; Audio Capture</h2>
          <button
            type="button"
            onClick={handleToggleMicTest}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold ${
              testingMic
                ? 'bg-red-600 text-white'
                : 'border border-indigo-300 dark:border-indigo-700 text-indigo-600 dark:text-indigo-300'
            }`}
          >
            {testingMic ? <Square className="w-3.5 h-3.5" /> : <Mic className="w-3.5 h-3.5" />}
            {testingMic ? 'Stop Mic Test' : 'Test Microphone'}
          </button>
        </div>

        {testingMic && (
          <AudioWaveform
            bars={micTest.waveformData}
            inputLevel={micTest.inputLevel}
            isRecording={testingMic}
          />
        )}

        <div>
          <label htmlFor="mic-sens" className="block text-xs font-medium mb-1">
            Microphone Sensitivity Gain: <strong>{form.mic_sensitivity.toFixed(1)}x</strong>
          </label>
          <input
            id="mic-sens"
            type="range"
            min={0.5}
            max={2.5}
            step={0.1}
            value={form.mic_sensitivity}
            onChange={(e) => setForm({ ...form, mic_sensitivity: Number(e.target.value) })}
            className="w-full accent-indigo-600"
          />
        </div>

        <div className="space-y-2.5 text-sm">
          <label className="flex items-center justify-between gap-3">
            <span>Browser Noise Suppression</span>
            <input
              type="checkbox"
              checked={form.noise_suppression}
              onChange={(e) => setForm({ ...form, noise_suppression: e.target.checked })}
              className="h-4 w-4 accent-indigo-600"
            />
          </label>

          <label className="flex items-center justify-between gap-3">
            <span>Echo Cancellation</span>
            <input
              type="checkbox"
              checked={form.echo_cancellation}
              onChange={(e) => setForm({ ...form, echo_cancellation: e.target.checked })}
              className="h-4 w-4 accent-indigo-600"
            />
          </label>
        </div>
      </section>

      <section className="rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 p-5 space-y-4">
        <h2 className="text-base font-semibold">Language, Segmentation &amp; Privacy</h2>

        <div className="space-y-3 text-sm">
          <label className="flex items-center justify-between gap-3">
            <span>Automatic Language Detection (recommended for mixed-language speech)</span>
            <input
              type="checkbox"
              checked={form.auto_language_detection}
              onChange={(e) => setForm({ ...form, auto_language_detection: e.target.checked })}
              className="h-4 w-4 accent-indigo-600"
            />
          </label>

          {!form.auto_language_detection && (
            <div>
              <label htmlFor="lang-override" className="block text-xs font-medium mb-1">
                Manual Source Language Override
              </label>
              <select
                id="lang-override"
                value={form.language_override}
                onChange={(e) =>
                  setForm({
                    ...form,
                    language_override: e.target.value as AppSettings['language_override'],
                  })
                }
                className="w-full rounded-xl border border-slate-200 dark:border-slate-600 bg-slate-50 dark:bg-slate-900 px-3 py-2 text-sm"
              >
                <option value="auto">Auto-Detect</option>
                <option value="en">English (en)</option>
                <option value="ta">Tamil (ta)</option>
                <option value="te">Telugu (te)</option>
                <option value="ml">Malayalam (ml)</option>
                <option value="hi">Hindi (hi)</option>
              </select>
            </div>
          )}

          <label className="flex items-center justify-between gap-3">
            <span>Voice Activity Detection (Silero VAD)</span>
            <input
              type="checkbox"
              checked={form.vad_enabled}
              onChange={(e) => setForm({ ...form, vad_enabled: e.target.checked })}
              className="h-4 w-4 accent-indigo-600"
            />
          </label>

          <label className="flex items-center justify-between gap-3">
            <span>Local NLLB-200 Indic Translation Fallback</span>
            <input
              type="checkbox"
              checked={form.enable_fallback_translation}
              onChange={(e) => setForm({ ...form, enable_fallback_translation: e.target.checked })}
              className="h-4 w-4 accent-indigo-600"
            />
          </label>

          <label className="flex items-center justify-between gap-3">
            <span>Lightweight Local Punctuation &amp; Capitalization Cleanup</span>
            <input
              type="checkbox"
              checked={form.grammar_correction}
              onChange={(e) => setForm({ ...form, grammar_correction: e.target.checked })}
              className="h-4 w-4 accent-indigo-600"
            />
          </label>

          <label className="flex items-center justify-between gap-3">
            <span>Automatically Save Translation History (off by default for privacy)</span>
            <input
              type="checkbox"
              checked={form.save_history}
              onChange={(e) => setForm({ ...form, save_history: e.target.checked })}
              className="h-4 w-4 accent-indigo-600"
            />
          </label>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-4 gap-4 pt-2">
          <div>
            <label htmlFor="vad-thresh" className="block text-xs font-medium mb-1">
              VAD Threshold
            </label>
            <input
              id="vad-thresh"
              type="number"
              min={0.1}
              max={0.9}
              step={0.05}
              value={form.vad_threshold}
              onChange={(e) => setForm({ ...form, vad_threshold: Number(e.target.value) })}
              className="w-full rounded-xl border border-slate-200 dark:border-slate-600 bg-slate-50 dark:bg-slate-900 px-3 py-2 text-sm"
            />
          </div>
          <div>
            <label htmlFor="silence-ms" className="block text-xs font-medium mb-1">
              Silence Endpoint (ms)
            </label>
            <input
              id="silence-ms"
              type="number"
              min={300}
              max={3000}
              step={100}
              value={form.silence_duration_ms}
              onChange={(e) => setForm({ ...form, silence_duration_ms: Number(e.target.value) })}
              className="w-full rounded-xl border border-slate-200 dark:border-slate-600 bg-slate-50 dark:bg-slate-900 px-3 py-2 text-sm"
            />
          </div>
          <div>
            <label htmlFor="win-sec" className="block text-xs font-medium mb-1">
              Preferred Window (s)
            </label>
            <input
              id="win-sec"
              type="number"
              min={3}
              max={30}
              step={1}
              value={form.stream_window_seconds}
              onChange={(e) => setForm({ ...form, stream_window_seconds: Number(e.target.value) })}
              className="w-full rounded-xl border border-slate-200 dark:border-slate-600 bg-slate-50 dark:bg-slate-900 px-3 py-2 text-sm"
            />
          </div>
          <div>
            <label htmlFor="ovl-sec" className="block text-xs font-medium mb-1">
              Overlap (s)
            </label>
            <input
              id="ovl-sec"
              type="number"
              min={0.5}
              max={5}
              step={0.5}
              value={form.stream_overlap_seconds}
              onChange={(e) => setForm({ ...form, stream_overlap_seconds: Number(e.target.value) })}
              className="w-full rounded-xl border border-slate-200 dark:border-slate-600 bg-slate-50 dark:bg-slate-900 px-3 py-2 text-sm"
            />
          </div>
        </div>

        <div className="pt-1">
          <label htmlFor="theme-select" className="block text-xs font-medium mb-1">
            Appearance Theme
          </label>
          <select
            id="theme-select"
            value={form.theme}
            onChange={(e) => setForm({ ...form, theme: e.target.value as AppSettings['theme'] })}
            className="w-full sm:w-48 rounded-xl border border-slate-200 dark:border-slate-600 bg-slate-50 dark:bg-slate-900 px-3 py-2 text-sm"
          >
            <option value="system">System</option>
            <option value="light">Light</option>
            <option value="dark">Dark</option>
          </select>
        </div>
      </section>

      <div className="flex items-center justify-between">
        <button
          type="button"
          onClick={handleReset}
          className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 dark:border-slate-600 px-4 py-2 text-sm font-medium"
        >
          <RotateCcw className="w-4 h-4" /> Reset Defaults
        </button>
        <button
          type="button"
          onClick={handleSave}
          disabled={saving}
          className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
        >
          <Save className="w-4 h-4" /> {saving ? 'Saving...' : 'Save Settings'}
        </button>
      </div>
    </div>
  );
}
