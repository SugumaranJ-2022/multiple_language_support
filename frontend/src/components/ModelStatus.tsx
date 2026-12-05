import { Cpu, CheckCircle2, Loader2, AlertTriangle, CircleDashed } from 'lucide-react';
import type { ModelStatus as ModelStatusType } from '../types';

interface ModelStatusProps {
  status: ModelStatusType | null;
}

export function ModelStatus({ status }: ModelStatusProps) {
  if (!status) {
    return (
      <div className="inline-flex items-center gap-2 rounded-lg border border-slate-200 dark:border-slate-700 px-3 py-1.5 text-xs text-slate-500 dark:text-slate-400">
        <CircleDashed className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />
        <span>Checking AI model...</span>
      </div>
    );
  }

  const badge =
    status.state === 'ready' ? (
      <span className="inline-flex items-center gap-1 text-emerald-600 dark:text-emerald-400 font-medium">
        <CheckCircle2 className="w-3.5 h-3.5" aria-hidden="true" /> Ready
      </span>
    ) : status.state === 'loading' ? (
      <span className="inline-flex items-center gap-1 text-amber-600 dark:text-amber-400 font-medium">
        <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" /> Loading
      </span>
    ) : status.state === 'error' ? (
      <span className="inline-flex items-center gap-1 text-red-600 dark:text-red-400 font-medium">
        <AlertTriangle className="w-3.5 h-3.5" aria-hidden="true" /> Error
      </span>
    ) : (
      <span className="inline-flex items-center gap-1 text-slate-600 dark:text-slate-300 font-medium">
        <CircleDashed className="w-3.5 h-3.5" aria-hidden="true" /> Standby (loads on demand)
      </span>
    );

  return (
    <div className="inline-flex flex-wrap items-center gap-3 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 px-3 py-1.5 text-xs">
      <span className="inline-flex items-center gap-1.5 font-medium text-slate-700 dark:text-slate-200">
        <Cpu className="w-3.5 h-3.5 text-indigo-600 dark:text-indigo-400" aria-hidden="true" />
        Whisper <span className="uppercase">{status.model_name}</span> ({status.device.toUpperCase()} /{' '}
        {status.compute_type})
      </span>
      <span className="text-slate-300 dark:text-slate-600">|</span>
      {badge}
    </div>
  );
}
