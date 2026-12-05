import { useEffect, useRef, useState } from 'react';
import { Copy, Check, Download, Save, Trash2, Edit3, Globe } from 'lucide-react';
import type { Segment } from '../types';
import { buildSrtContent, downloadTextFile } from '../utils/exportClient';

interface TranslationOutputProps {
  finalText: string;
  partialText?: string;
  editedText: string | null;
  onEditText: (text: string) => void;
  onSaveSession?: () => void;
  onClear?: () => void;
  segments?: Segment[];
  isSaving?: boolean;
  savedId?: string | null;
  translationStatus?: string;
}

export function TranslationOutput({
  finalText,
  partialText = '',
  editedText,
  onEditText,
  onSaveSession,
  onClear,
  segments = [],
  isSaving = false,
  savedId = null,
  translationStatus = 'idle',
}: TranslationOutputProps) {
  const [copied, setCopied] = useState(false);
  const [confirmClear, setConfirmClear] = useState(false);
  const [isEditing, setIsEditing] = useState(false);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  const activeText = editedText !== null ? editedText : finalText;
  const isUserEdited = editedText !== null && editedText !== finalText;
  const words = activeText.trim() ? activeText.trim().split(/\s+/).length : 0;
  const chars = activeText.trim().length;

  useEffect(() => {
    if (!isEditing && textareaRef.current) {
      textareaRef.current.scrollTop = textareaRef.current.scrollHeight;
    }
  }, [activeText, partialText, isEditing]);

  const handleCopy = async () => {
    if (!activeText.trim()) return;
    await navigator.clipboard.writeText(activeText);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const handleDownloadTxt = () => {
    if (!activeText.trim()) return;
    downloadTextFile(activeText, 'linguavoice-english-translation.txt');
  };

  const handleDownloadSrt = () => {
    if (!activeText.trim()) return;
    const srt = buildSrtContent(activeText, segments);
    downloadTextFile(srt, 'linguavoice-subtitles.srt', 'application/x-subrip');
  };

  return (
    <div className="rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 shadow-sm flex flex-col">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 dark:border-slate-700 px-4 py-3">
        <div className="flex flex-wrap items-center gap-2">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-white flex items-center gap-1.5">
            <Globe className="w-4 h-4 text-emerald-600 dark:text-emerald-400" aria-hidden="true" />
            English Translation
          </h2>
          <span className="rounded-full bg-emerald-50 dark:bg-emerald-950/60 border border-emerald-200 dark:border-emerald-800 px-2 py-0.5 text-[11px] font-medium text-emerald-700 dark:text-emerald-300">
            English (en)
          </span>
          {translationStatus === 'translating' && (
            <span className="rounded-full bg-indigo-100 dark:bg-indigo-900/40 px-2 py-0.5 text-[11px] font-medium text-indigo-700 dark:text-indigo-300">
              Translating...
            </span>
          )}
          {isUserEdited ? (
            <span className="inline-flex items-center gap-1 rounded-full bg-amber-100 dark:bg-amber-900/40 px-2 py-0.5 text-[11px] font-medium text-amber-800 dark:text-amber-300">
              <Edit3 className="w-3 h-3" aria-hidden="true" /> Edited
            </span>
          ) : (
            <span className="rounded-full bg-slate-100 dark:bg-slate-700 px-2 py-0.5 text-[11px] font-medium text-slate-600 dark:text-slate-300">
              AI Generated
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => {
              setIsEditing(!isEditing);
              if (!isEditing) textareaRef.current?.focus();
            }}
            className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1.5 text-xs font-medium ${
              isEditing
                ? 'border-indigo-500 bg-indigo-50 text-indigo-700 dark:bg-indigo-950/60 dark:text-indigo-300'
                : 'border-slate-200 dark:border-slate-600 text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-700'
            }`}
          >
            <Edit3 className="w-3.5 h-3.5" /> {isEditing ? 'Done' : 'Edit'}
          </button>

          <button
            type="button"
            onClick={handleCopy}
            disabled={!activeText.trim()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-slate-600 px-2.5 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-700 disabled:opacity-40"
          >
            {copied ? <Check className="w-3.5 h-3.5 text-emerald-500" /> : <Copy className="w-3.5 h-3.5" />}
            {copied ? 'Copied' : 'Copy'}
          </button>

          <button
            type="button"
            onClick={handleDownloadTxt}
            disabled={!activeText.trim()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-slate-600 px-2.5 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-700 disabled:opacity-40"
          >
            <Download className="w-3.5 h-3.5" /> TXT
          </button>

          <button
            type="button"
            onClick={handleDownloadSrt}
            disabled={!activeText.trim()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-slate-600 px-2.5 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-700 disabled:opacity-40"
          >
            <Download className="w-3.5 h-3.5" /> SRT
          </button>

          {onSaveSession && (
            <button
              type="button"
              onClick={onSaveSession}
              disabled={!activeText.trim() || isSaving}
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-700 disabled:opacity-40"
            >
              <Save className="w-3.5 h-3.5" />
              {isSaving ? 'Saving...' : savedId ? 'Saved' : 'Save'}
            </button>
          )}

          {onClear && (
            confirmClear ? (
              <div className="inline-flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => {
                    onClear();
                    setConfirmClear(false);
                  }}
                  className="rounded-lg bg-red-600 px-2.5 py-1.5 text-xs font-medium text-white hover:bg-red-700"
                >
                  Confirm
                </button>
                <button
                  type="button"
                  onClick={() => setConfirmClear(false)}
                  className="rounded-lg border border-slate-300 dark:border-slate-600 px-2 py-1.5 text-xs"
                >
                  Cancel
                </button>
              </div>
            ) : (
              <button
                type="button"
                onClick={() => setConfirmClear(true)}
                disabled={!activeText.trim() && !partialText.trim()}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 dark:border-slate-600 px-2.5 py-1.5 text-xs font-medium text-red-600 dark:text-red-400 hover:bg-red-50 dark:hover:bg-red-950/30 disabled:opacity-40"
              >
                <Trash2 className="w-3.5 h-3.5" /> Clear
              </button>
            )
          )}
        </div>
      </div>

      <div className="p-4 space-y-3 flex-1">
        <label htmlFor="english-output-editor" className="sr-only">
          Editable English Translation Output
        </label>
        <textarea
          ref={textareaRef}
          id="english-output-editor"
          value={activeText}
          onChange={(e) => onEditText(e.target.value)}
          readOnly={!isEditing}
          placeholder="Your semantic English translation will appear here continuously as you speak..."
          rows={9}
          className="w-full resize-y rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-900/60 p-3.5 text-sm leading-relaxed text-slate-900 dark:text-slate-100 placeholder:text-slate-400"
        />

        {partialText && (
          <div
            aria-live="polite"
            className="rounded-lg border border-indigo-200 dark:border-indigo-800 bg-indigo-50/70 dark:bg-indigo-950/40 px-3 py-2 text-xs text-indigo-800 dark:text-indigo-200"
          >
            <span className="font-semibold mr-1.5">Preliminary:</span>
            <span>{partialText}</span>
          </div>
        )}
      </div>

      <div className="flex items-center justify-between border-t border-slate-200 dark:border-slate-700 px-4 py-2.5 text-xs text-slate-500 dark:text-slate-400">
        <span>Words: {words} | Characters: {chars}</span>
        <span>Target Language: English (en)</span>
      </div>
    </div>
  );
}
