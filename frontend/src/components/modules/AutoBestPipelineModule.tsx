import { ModulePipelineCard } from './ModulePipelineCard';

export function AutoBestPipelineModule() {
  return (
    <ModulePipelineCard
      moduleKey="auto-best"
      title="Module 4: Auto-Best (Tiny + Base + Small) → NLLB-200"
      subtitle="Evaluates all 3 Whisper INT8 models, automatically selects the best output, and translates to English via NLLB-200 Distilled"
      badgeText="Auto-Best Selector · English Output"
      accentClass="bg-amber-50 text-amber-700 dark:bg-amber-950/60 dark:text-amber-300"
    />
  );
}
