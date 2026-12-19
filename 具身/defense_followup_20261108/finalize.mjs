import { finalizePresentation } from '/Users/liubeibeizzicloud.com/.codex/plugins/cache/openai-primary-runtime/presentations/26.1105.12137/skills/presentations/container_tools/artifact_tool_utils.mjs';
const root='/Users/liubeibeizzicloud.com/Documents/ChatGPT/具身/defense_followup_20261108';
const skill='/Users/liubeibeizzicloud.com/.codex/plugins/cache/openai-primary-runtime/presentations/26.1105.12137/skills/presentations';
const tables=Array.from({length:18},(_,i)=>i+1);
const result=await finalizePresentation({
 workspaceDir:root,
 candidatePath:root+'/build/candidate_v2.pptx',
 finalPath:root+'/output/continuation_defense.pptx',
 pythonExecutable:'/Users/liubeibeizzicloud.com/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3',
 integrityValidatorPath:skill+'/container_tools/inspect_presentation_package_integrity.py',
 layoutValidatorPath:skill+'/container_tools/inspect_presentation_layout_geometry.py',
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit',...tables.flatMap(n=>['--require-native-table-slide',String(n)])],
 requiredNativeTableOwnerSlides:tables,
 fontPolicy:{basis:'design',families:['Arial Unicode MS']},
 verifyArtifactToolImport:true,
 receiptPath:root+'/qa/finalization.json'
});
console.log(JSON.stringify(result,null,2));
