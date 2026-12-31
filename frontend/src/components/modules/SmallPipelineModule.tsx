import { ModulePipelineCard } from './ModulePipelineCard';

export function SmallPipelineModule() {
  return (
    <ModulePipelineCard
      moduleKey="small"
      title="Module 3: Whisper Small → NLLB-200"
      subtitle="Input: Speech audio · STT: Whisper Small INT8 (240.32 MB) · Output: NLLB-200 Distilled English only"
      badgeText="High Accuracy · English Output"
      accentClass="bg-indigo-50 text-indigo-700 dark:bg-indigo-950/60 dark:text-indigo-300"
    />
  );
}
