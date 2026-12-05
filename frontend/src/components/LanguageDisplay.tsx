import { Globe, ArrowRight, Sparkles } from 'lucide-react';

const LANG_LABELS: Record<string, string> = {
  en: 'English',
  ta: 'Tamil',
  te: 'Telugu',
  ml: 'Malayalam',
  hi: 'Hindi',
  auto: 'Auto-Detect',
  unknown: 'Detecting...',
};

interface LanguageDisplayProps {
  detectedLanguages: string[];
  autoDetectEnabled?: boolean;
  languageOverride?: string;
}

export function LanguageDisplay({
  detectedLanguages,
  autoDetectEnabled = true,
  languageOverride = 'auto',
}: LanguageDisplayProps) {
  const isMixed = detectedLanguages.length > 1;

  return (
    <div className="flex flex-wrap items-center gap-2 text-xs">
      <span className="inline-flex items-center gap-1.5 rounded-full bg-indigo-50 dark:bg-indigo-950/60 border border-indigo-200 dark:border-indigo-800 px-3 py-1 font-medium text-indigo-700 dark:text-indigo-300">
        <Sparkles className="w-3.5 h-3.5" aria-hidden="true" />
        {autoDetectEnabled && languageOverride === 'auto'
          ? 'Auto-Detect: Enabled'
          : `Override: ${LANG_LABELS[languageOverride] || languageOverride}`}
      </span>

      <ArrowRight className="w-3.5 h-3.5 text-slate-400" aria-hidden="true" />

      <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-50 dark:bg-emerald-950/60 border border-emerald-200 dark:border-emerald-800 px-3 py-1 font-medium text-emerald-700 dark:text-emerald-300">
        <Globe className="w-3.5 h-3.5" aria-hidden="true" />
        Output: English Only
      </span>

      {detectedLanguages.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5 ml-1">
          <span className="text-slate-500 dark:text-slate-400">Detected:</span>
          {detectedLanguages.map((code) => (
            <span
              key={code}
              className="rounded-md bg-cyan-50 dark:bg-cyan-950/50 border border-cyan-200 dark:border-cyan-800 px-2 py-0.5 font-medium text-cyan-800 dark:text-cyan-300"
            >
              {LANG_LABELS[code] || code.toUpperCase()}
            </span>
          ))}
          {isMixed && (
            <span className="rounded-md bg-amber-50 dark:bg-amber-950/50 border border-amber-200 dark:border-amber-800 px-2 py-0.5 font-medium text-amber-800 dark:text-amber-300">
              Mixed-Language
            </span>
          )}
        </div>
      )}
    </div>
  );
}
