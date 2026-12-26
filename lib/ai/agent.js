/**
 * Agent tool loop (ADR-034 §1): call the model with tools, run each tool as the user, return
 * results, repeat until a final answer or MAX_STEPS. Steps are reported through onEvent so
 * the chat can show them; UI payloads (tables, confirm cards) travel beside the answer and
 * never into the model's context.
 */
import { toolInputProgress } from './tool-progress.js';
import { createClaudeTurn } from './claude.js';
import { executeTool, toolsFor } from './tools.js';

export const MAX_STEPS = 8;

// Tests swap in a fake model; production always uses the Messages API.
let defaultCallModel = createClaudeTurn;
export function setAgentModelCaller(fn) {
  defaultCallModel = fn || createClaudeTurn;
}

export function agentEnabled() {
  return String(process.env.W4H_AI_AGENT ?? '1') !== '0';
}

export const AGENT_INSTRUCTIONS = `
## Tools (agent mode)
You can call tools to look things up and to propose actions in this W4H project.
- Start with get_project_overview, then list_dataset_signals before writing SQL.
- run_query runs one read-only PostgreSQL SELECT on a dataset of this project. Use the \`table\` names from list_dataset_signals and their columns. Prefer aggregates (per subject, per day). The user sees the rows; you only get columns, a row count and numeric summaries, so describe results from those and never invent values.
- Never ask for, print or guess subject identifiers, names or other identifiers.
- Numbers you report must come from tool results, not your own arithmetic on guesses.
- For time series use the ts_* tools (resample, align, coverage, rolling, compare periods) instead of writing bucketing or window SQL; use run_query for anything else. Use show_chart when a picture helps; describe it from the ranges you get.
- Their results can be saved like any query: pass the roles they return to propose_save_as_signal.
- Catalog first: before computing a known measure (METs, wear compliance, heart-rate anomalies, …), call find_method. Prefer a signal already computed by a reviewed method, then propose running that method; compute it yourself only if none fits, say yours is unreviewed, and tag it with the measure when saving.
- Signals marked only_this_project are this project's own saved results. You cannot validate or share signals; a project member does that.
- To change anything, use a propose_* tool. Nothing happens until the user confirms the card in the chat, so never say an action is done. To keep a computed result as data (like METs), run the query, then propose_save_as_signal.
- If a tool returns an error, explain it plainly and try another way at most once.
- Keep the final answer short: what you found, with links from search_help when useful.
- Never mention ADRs or internal design docs.
- To draft a new contribution of any catalog kind (notebook, CLI, script, SQL, Postgres extension, sample dataset), call start_contribution then fill files with write_module_file. Then propose_save_team_module so a team Admin can keep it on the team. Notebooks are files in the zip; W4H does not host or run them.
- For a custom activPAL importer (PALAnalysis / PALbatch Events CSV), call start_activpal_importer with the header line only — Time is Excel serial, ActivityCode 0/1/2 plus the team's custom codes, comma or semicolon. Never ask them to paste data rows or wearer ids. Then propose_save_team_module.
- After a team save (or when they ask how to share it), propose_navigation to /docs/team-importers for an importer (label “How to test and share it”) or /docs/submit-a-contribution otherwise (label “How to share it”). Sharing happens on the team page: download, public GitHub repository, paste its address, Submit to W4H; the Super admin lists it. W4H will not run run.sh.
- If the user message includes dump_profiles (headers/types from a CSV they dropped), treat that as the file shape. For activpal_events call start_activpal_importer with header_line. Do not ask for data rows.`;

/**
 * @param {object} p
 * @param {(e:object)=>void} [p.onEvent] receives {type:'tool_start'|'tool_end', ...}
 * @returns {{ text, model, usage, steps, artifacts }}
 */
export async function runAgent({
  apiKey,
  model,
  effort,
  system,
  messages,
  ctx,
  onEvent = () => {},
  onDelta,
  onThinking,
  signal,
  maxSteps = MAX_STEPS,
  callModel,
}) {
  const call = callModel || defaultCallModel;
  const tools = toolsFor(ctx).map(({ name, description, input_schema }) => ({ name, description, input_schema }));
  const convo = messages.map((m) => ({ role: m.role, content: m.content }));
  const usage = { input_tokens: 0, output_tokens: 0 };
  const steps = [];
  const artifacts = [];
  let modelOut = model;
  const fullSystem = `${system}\n${AGENT_INSTRUCTIONS}`;
  const progress = toolInputProgress(onEvent);

  for (let step = 0; ; step += 1) {
    const last = step >= maxSteps;
    const res = await call({
      apiKey,
      model,
      effort,
      system: last ? `${fullSystem}\n\nThe tool step limit is reached: answer now with what you have.` : fullSystem,
      messages: convo,
      tools,
      toolChoice: last ? 'none' : undefined,
      maxTokens: 4096,
      onDelta,
      onThinking,
      progress,
      signal,
    });
    usage.input_tokens += res.usage?.input_tokens || 0;
    usage.output_tokens += res.usage?.output_tokens || 0;
    modelOut = res.model || modelOut;
    const uses = (res.content || []).filter((b) => b.type === 'tool_use');
    if (last || res.stop_reason !== 'tool_use' || !uses.length) {
      const text = (res.content || []).filter((b) => b.type === 'text').map((b) => b.text).join('\n').trim();
      return { text, model: modelOut, usage, steps, artifacts };
    }
    convo.push({ role: 'assistant', content: res.content });
    const results = [];
    for (const use of uses) {
      onEvent({ type: 'tool_start', id: use.id, name: use.name });
      const out = await executeTool(use.name, use.input, ctx);
      const record = { id: use.id, name: use.name, ok: out.ok, summary: out.summary, ms: out.ms, class: out.class || null };
      steps.push(record);
      if (out.ui) artifacts.push({ ...out.ui, tool: use.name, step_id: use.id });
      onEvent({ type: 'tool_end', ...record, ui: out.ui || null });
      results.push({ type: 'tool_result', tool_use_id: use.id, content: out.modelText, ...(out.ok ? {} : { is_error: true }) });
    }
    convo.push({ role: 'user', content: results });
  }
}
