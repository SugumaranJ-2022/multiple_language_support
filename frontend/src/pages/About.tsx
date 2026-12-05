export function About() {
  return (
    <div className="space-y-6 max-w-3xl">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">About LinguaVoice AI</h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Speak in any supported language. Understand in English.
        </p>
      </div>

      <section className="rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 p-5 space-y-2 text-sm">
        <h2 className="text-base font-semibold">Project Objective</h2>
        <p className="text-slate-600 dark:text-slate-300">
          LinguaVoice AI enables natural multilingual speech recognition and semantic English translation
          without requiring manual language switching. Users can speak in English, Tamil, Telugu, Malayalam,
          Hindi, or switch between languages mid-sentence during live microphone recording or audio file upload.
        </p>
      </section>

      <section className="rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 p-5 space-y-2 text-sm">
        <h2 className="text-base font-semibold">Supported Languages (Input → English Output)</h2>
        <ul className="list-disc pl-5 space-y-1 text-slate-600 dark:text-slate-300">
          <li>English (en) → English text</li>
          <li>Tamil (ta) → English text</li>
          <li>Telugu (te) → English text</li>
          <li>Malayalam (ml) → English text</li>
          <li>Hindi (hi) → English text</li>
          <li>Mixed / Code-Switched Speech (Auto) → English text</li>
        </ul>
      </section>

      <section className="rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 p-5 space-y-2 text-sm">
        <h2 className="text-base font-semibold">AI Engine &amp; Privacy</h2>
        <p className="text-slate-600 dark:text-slate-300">
          Powered locally by Faster-Whisper (CTranslate2) and Silero VAD. Once model weights are cached,
          speech recognition, English translation, local SQLite history, and exports run offline on your
          CPU (INT8) or optional NVIDIA CUDA GPU without sending audio to external paid APIs.
        </p>
      </section>

      <section className="rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 p-5 space-y-2 text-sm">
        <h2 className="text-base font-semibold">Known Limitations &amp; Troubleshooting</h2>
        <ul className="list-disc pl-5 space-y-1 text-slate-600 dark:text-slate-300">
          <li>Rapid intra-word code-switching in noisy environments may benefit from Whisper Medium or Large V3.</li>
          <li>Ensure microphone permissions are granted in your browser on localhost or HTTPS.</li>
          <li>If GPU initialization fails, the backend automatically falls back to CPU INT8 mode.</li>
        </ul>
      </section>
    </div>
  );
}
