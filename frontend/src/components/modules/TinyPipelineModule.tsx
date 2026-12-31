import { ModulePipelineCard } from './ModulePipelineCard';

export function TinyPipelineModule() {
  return (
    <ModulePipelineCard
      moduleKey="tiny"
      title="Module 1: Whisper Tiny → NLLB-200"
      subtitle="Input: Speech audio · STT: Whisper Tiny INT8 (42.26 MB) · Output: NLLB-200 Distilled English only"
      badgeText="Ultra-Fast · English Output"
      accentClass="bg-cyan-50 text-cyan-700 dark:bg-cyan-950/60 dark:text-cyan-300"
    />
  );
}
