import { TinyPipelineModule } from '../components/modules/TinyPipelineModule';
import { BasePipelineModule } from '../components/modules/BasePipelineModule';
import { SmallPipelineModule } from '../components/modules/SmallPipelineModule';
import { AutoBestPipelineModule } from '../components/modules/AutoBestPipelineModule';

export function ModelModules() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">Dedicated Speech-to-English Modules</h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Four independent offline pipelines: Whisper Tiny, Base, Small, and Auto-Best (comparing all three), each outputting validated NLLB-200 Distilled English text only.
        </p>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
        <TinyPipelineModule />
        <BasePipelineModule />
        <SmallPipelineModule />
        <AutoBestPipelineModule />
      </div>
    </div>
  );
}
