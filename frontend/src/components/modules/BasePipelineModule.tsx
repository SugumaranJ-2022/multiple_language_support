import { ModulePipelineCard } from './ModulePipelineCard';

export function BasePipelineModule() {
  return (
    <ModulePipelineCard
      moduleKey="base"
      title="Module 2: Whisper Base → NLLB-200"
      subtitle="Input: Speech audio · STT: Whisper Base INT8 (76.47 MB) · Output: NLLB-200 Distilled English only"
      badgeText="Fast · English Output"
      accentClass="bg-emerald-50 text-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-300"
    />
  );
}
