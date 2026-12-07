import { useEffect, useState } from 'react';
import { Search, Trash2, Download, Copy, Check, Save } from 'lucide-react';
import {
  clearAllHistory,
  deleteHistorySession,
  fetchHistory,
  getExportUrl,
  updateHistorySession,
} from '../services/api';
import type { ExportScope, HistorySession } from '../types';

export function History() {
  const [sessions, setSessions] = useState<HistorySession[]>([]);
  const [total, setTotal] = useState(0);
  const [search, setSearch] = useState('');
  const [language, setLanguage] = useState('all');
  const [model, setModel] = useState('all');
  const [selected, setSelected] = useState<HistorySession | null>(null);
  const [sourceDraft, setSourceDraft] = useState('');
  const [editDraft, setEditDraft] = useState('');
  const [exportScope, setExportScope] = useState<ExportScope>('both');
  const [copied, setCopied] = useState(false);
  const [confirmClearAll, setConfirmClearAll] = useState(false);
  const [loading, setLoading] = useState(true);

  const load = async () => {
    setLoading(true);
    try {
      const res = await fetchHistory({
        search: search || undefined,
        language: language !== 'all' ? language : undefined,
        model: model !== 'all' ? model : undefined,
      });
      setSessions(res.items);
      setTotal(res.total);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [search, language, model]);

  const selectSession = (s: HistorySession) => {
    setSelected(s);
    setSourceDraft(s.edited_source_text ?? s.original_source_text ?? '');
    setEditDraft(s.edited_english_text ?? s.original_english_text);
  };

  const handleSaveEdit = async () => {
    if (!selected) return;
    const updated = await updateHistorySession(selected.id, {
      edited_source_text: sourceDraft,
      edited_english_text: editDraft,
    });
    setSelected(updated);
    setSessions((prev) => prev.map((item) => (item.id === updated.id ? updated : item)));
  };

  const handleDelete = async (id: string) => {
    await deleteHistorySession(id);
    if (selected?.id === id) setSelected(null);
    load();
  };

  const handleClearAll = async () => {
    await clearAllHistory();
    setSelected(null);
    setConfirmClearAll(false);
    load();
  };

  const handleCopy = async (text: string) => {
    await navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Translation History</h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            {total} saved session{total === 1 ? '' : 's'} stored locally in SQLite.
          </p>
        </div>

        {sessions.length > 0 && (
          confirmClearAll ? (
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handleClearAll}
                className="rounded-lg bg-red-600 px-3 py-1.5 text-xs font-semibold text-white"
              >
                Confirm Clear All
              </button>
              <button
                type="button"
                onClick={() => setConfirmClearAll(false)}
                className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs"
              >
                Cancel
              </button>
            </div>
          ) : (
            <button
              type="button"
              onClick={() => setConfirmClearAll(true)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-red-300 px-3 py-1.5 text-xs font-medium text-red-600 hover:bg-red-50 dark:hover:bg-red-950/30"
            >
              <Trash2 className="w-3.5 h-3.5" /> Clear All
            </button>
          )
        )}
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
        <div className="relative">
          <Search className="w-4 h-4 absolute left-3 top-2.5 text-slate-400" aria-hidden="true" />
          <input
            type="search"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search transcripts or translations..."
            className="w-full rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 pl-9 pr-3 py-2 text-sm"
          />
        </div>

        <select
          aria-label="Filter by detected language"
          value={language}
          onChange={(e) => setLanguage(e.target.value)}
          className="rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 px-3 py-2 text-sm"
        >
          <option value="all">All Languages</option>
          <option value="en">English</option>
          <option value="ta">Tamil</option>
          <option value="te">Telugu</option>
          <option value="ml">Malayalam</option>
          <option value="hi">Hindi</option>
        </select>

        <select
          aria-label="Filter by Whisper model"
          value={model}
          onChange={(e) => setModel(e.target.value)}
          className="rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 px-3 py-2 text-sm"
        >
          <option value="all">All Models</option>
          <option value="base">Whisper Base</option>
          <option value="small">Whisper Small</option>
          <option value="medium">Whisper Medium</option>
          <option value="large-v3">Whisper Large V3</option>
        </select>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-5 space-y-2.5">
          {loading ? (
            <div className="text-sm text-slate-500">Loading history...</div>
          ) : sessions.length === 0 ? (
            <div className="rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 p-6 text-sm text-slate-500 text-center space-y-1">
              <p className="font-medium text-slate-700 dark:text-slate-300">No saved translation sessions found.</p>
              <p className="text-xs">
                Click <strong>Save</strong> on the Live Translator after a translation, or enable automatic history saving in <strong>Settings</strong>.
              </p>
            </div>
          ) : (
            sessions.map((s) => (
              <div
                key={s.id}
                onClick={() => selectSession(s)}
                className={`cursor-pointer rounded-xl border p-4 transition-colors ${
                  selected?.id === s.id
                    ? 'border-indigo-500 bg-indigo-50/50 dark:bg-indigo-950/30'
                    : 'border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 hover:border-indigo-300'
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <h3 className="text-sm font-semibold truncate">{s.title}</h3>
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      handleDelete(s.id);
                    }}
                    aria-label={`Delete ${s.title}`}
                    className="text-slate-400 hover:text-red-500"
                  >
                    <Trash2 className="w-4 h-4" />
                  </button>
                </div>
                {s.original_source_text && (
                  <p className="mt-1 text-xs text-cyan-700 dark:text-cyan-300 line-clamp-1">
                    {s.edited_source_text ?? s.original_source_text}
                  </p>
                )}
                <p className="mt-0.5 text-xs text-slate-500 line-clamp-2">
                  {s.edited_english_text ?? s.original_english_text}
                </p>
                <div className="mt-2 flex flex-wrap gap-2 text-[11px] text-slate-400">
                  <span>{new Date(s.created_at).toLocaleString()}</span>
                  <span>• {s.model_name}</span>
                  <span>• {s.detected_languages.join(', ') || 'auto'}</span>
                </div>
              </div>
            ))
          )}
        </div>

        <div className="lg:col-span-7">
          {selected ? (
            <div className="rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-base font-semibold">{selected.title}</h2>
                <div className="flex flex-wrap items-center gap-1.5">
                  <select
                    aria-label="Export scope"
                    value={exportScope}
                    onChange={(e) => setExportScope(e.target.value as ExportScope)}
                    className="rounded-lg border border-slate-200 dark:border-slate-600 bg-slate-50 dark:bg-slate-900 px-2 py-1 text-xs"
                  >
                    <option value="both">Export: Both</option>
                    <option value="english">Export: English Only</option>
                    <option value="source">Export: Original Only</option>
                  </select>

                  <button
                    type="button"
                    onClick={() => handleCopy(editDraft)}
                    className="inline-flex items-center gap-1 rounded-lg border border-slate-200 dark:border-slate-600 px-2.5 py-1 text-xs"
                  >
                    {copied ? <Check className="w-3.5 h-3.5 text-emerald-500" /> : <Copy className="w-3.5 h-3.5" />}
                    Copy
                  </button>

                  {(['txt', 'json', 'srt', 'vtt', 'pdf', 'docx'] as const).map((fmt) => (
                    <a
                      key={fmt}
                      href={getExportUrl(selected.id, fmt, exportScope)}
                      download
                      className="inline-flex items-center gap-1 rounded-lg border border-slate-200 dark:border-slate-600 px-2 py-1 text-xs uppercase hover:bg-slate-100 dark:hover:bg-slate-700"
                    >
                      <Download className="w-3 h-3" /> {fmt}
                    </a>
                  ))}
                </div>
              </div>

              <div>
                <label className="block text-xs font-medium text-cyan-700 dark:text-cyan-300 mb-1">
                  Original-Language Transcription
                </label>
                <textarea
                  value={sourceDraft}
                  onChange={(e) => setSourceDraft(e.target.value)}
                  rows={4}
                  placeholder="No original-language transcription recorded for this session."
                  className="w-full rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-900 p-3 text-sm"
                />
              </div>

              <div>
                <label className="block text-xs font-medium text-emerald-700 dark:text-emerald-300 mb-1">
                  English Translation
                </label>
                <textarea
                  value={editDraft}
                  onChange={(e) => setEditDraft(e.target.value)}
                  rows={5}
                  className="w-full rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-900 p-3 text-sm"
                />
              </div>

              <div className="flex items-center justify-between">
                <span className="text-xs text-slate-500">
                  {selected.edited_english_text || selected.edited_source_text
                    ? 'Contains user edits'
                    : 'Original AI output'}
                </span>
                <button
                  type="button"
                  onClick={handleSaveEdit}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
                >
                  <Save className="w-3.5 h-3.5" /> Save Changes
                </button>
              </div>
            </div>
          ) : (
            <div className="rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 p-8 text-center text-sm text-slate-500">
              Select a session from the list to view, edit, or export it.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
