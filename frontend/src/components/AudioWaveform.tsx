interface AudioWaveformProps {
  bars: number[];
  inputLevel: number;
  isRecording: boolean;
  isPaused?: boolean;
}

export function AudioWaveform({ bars, inputLevel, isRecording, isPaused = false }: AudioWaveformProps) {
  return (
    <div className="rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-100/70 dark:bg-slate-800/60 p-4">
      <div className="flex items-center justify-between mb-2 text-xs font-medium text-slate-600 dark:text-slate-300">
        <span className="flex items-center gap-2">
          <span
            className={`inline-block h-2.5 w-2.5 rounded-full ${
              isRecording && !isPaused
                ? 'bg-red-500 animate-pulse'
                : isPaused
                  ? 'bg-amber-500'
                  : 'bg-slate-400'
            }`}
            aria-hidden="true"
          />
          {isRecording && !isPaused
            ? 'Live Microphone Input'
            : isPaused
              ? 'Recording Paused'
              : 'Microphone Idle'}
        </span>
        <span>Input Level: {inputLevel}%</span>
      </div>

      <div
        className="flex items-end justify-between gap-1 h-16 px-1"
        role="img"
        aria-label={`Audio waveform showing ${inputLevel}% input level`}
      >
        {bars.map((val, idx) => {
          const heightPct = Math.max(6, isRecording && !isPaused ? val : 6);
          return (
            <div
              key={idx}
              className={`flex-1 rounded-full transition-all duration-75 ${
                isRecording && !isPaused
                  ? 'bg-indigo-600 dark:bg-indigo-400'
                  : 'bg-slate-300 dark:bg-slate-600'
              }`}
              style={{ height: `${heightPct}%` }}
            />
          );
        })}
      </div>

      <div className="mt-2 h-1.5 w-full rounded-full bg-slate-200 dark:bg-slate-700 overflow-hidden">
        <div
          className="h-full bg-cyan-500 transition-all duration-100"
          style={{ width: `${Math.min(100, inputLevel)}%` }}
        />
      </div>
    </div>
  );
}
