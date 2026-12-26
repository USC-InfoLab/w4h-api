import express from 'express';
import { authenticate, requirePlatformAdmin } from '../auth.js';
import { isSuperAdmin } from '../lib/utils/user.js';
import { recordUsageEventSafe } from '../lib/utils/usage.js';
import { writeAuditLogSafe } from '../lib/utils/audit.js';
import { redactPhi, reviewPhi, scanPhiText } from '../lib/ai/phi.js';
import { createClaudeMessage, streamClaudeMessage, isAllowedChatModel, listChatModels, resolveChatEffort } from '../lib/ai/claude.js';
import { AUTO_MODEL, pickAutoModel } from '../lib/ai/auto-model.js';
import {
  DEV_BILLING_SOURCE,
  createClaudeCodeDevMessage,
  streamClaudeCodeDevMessage,
  runClaudeCodeDevAgent,
} from '../lib/ai/claude-code-dev.js';
import { estimateTokens, stripSuggestions } from '../lib/ai/reply.js';
import { readAttachments, readDumpProfiles, withAttachments, withDumpProfiles, dumpProfileText } from '../lib/ai/attachments.js';
import { publicChatError } from '../lib/ai/errors.js';
import { buildSystemPrompt } from '../lib/ai/prompt.js';
import { agentEnabled, runAgent } from '../lib/ai/agent.js';
import { canReadProject, resolveProjectId } from '../lib/project-access.js';
import {
  authorizeAiCall,
  getAiStatus,
  getPlatformAiSettings,
  publicPlatformSettingsWithProbe,
  updatePlatformAiSettings,
  getTeamAiSettings,
  publicTeamSettings,
  updateTeamAiSettings,
  userCanManageTeamAi,
  userCanUseTeam,
  listTeamQuotaRows,
  getTeamAiUsage,
  getLabAiSettings,
  updateLabAiSettings,
  getLabAiUsage,
} from '../lib/ai/keys.js';
import { isLabAdmin, isOnLab } from '../lib/labs.js';
import {
  listConversations,
  getConversation,
  createConversation,
  updateConversation,
  deleteConversation,
  appendTurn,
} from '../lib/ai/conversations.js';
import { zipConversationDraft } from '../lib/ai/module-draft.js';

const router = express.Router();

/** Where the previous question was asked: display names only, dropped if they look like PHI. */
function previousContextFromBody(prev) {
  if (!prev || typeof prev !== 'object') return null;
  const name = (v) => {
    const s = typeof v === 'string' ? v.replace(/[\r\n<>`"]/g, ' ').trim().slice(0, 120) : '';
    return s && !scanPhiText(s).blocked ? s : null;
  };
  return {
    shell: prev.shell === 'admin' ? 'admin' : 'app',
    teamName: name(prev.team_name),
    projectName: name(prev.project_name),
  };
}

function contextFromBody(body = {}) {
  return {
    shell: body.shell === 'admin' ? 'admin' : 'app',
    route: String(body.route || '').slice(0, 200),
    teamId: body.team_id && body.team_id !== 'null' && body.team_id !== 'undefined' ? body.team_id : null,
    teamName: body.team_name ? String(body.team_name).slice(0, 120) : null,
    projectId: body.project_id || null,
    datasetId: body.dataset_id || null,
    docSlug: body.doc_slug ? String(body.doc_slug).slice(0, 200) : null,
    contributionSlug: body.contribution_slug ? String(body.contribution_slug).slice(0, 200) : null,
    previousContext: previousContextFromBody(body.previous_context),
    stream: body.stream === true,
  };
}

router.get('/status', authenticate, async (req, res) => {
  try {
    const ctx = contextFromBody(req.query);
    const status = await getAiStatus({
      user: req.user,
      teamId: ctx.teamId,
      shell: ctx.shell,
    });
    res.json(status);
  } catch (err) {
    console.error('ai status:', err);
    res.status(500).json({ error: err.message });
  }
});

router.get('/settings/platform', authenticate, requirePlatformAdmin, async (_req, res) => {
  try {
    const full = await getPlatformAiSettings();
    const teams = await listTeamQuotaRows();
    res.json({ ...(await publicPlatformSettingsWithProbe(full)), teams });
  } catch (err) {
    console.error('ai platform settings:', err);
    res.status(500).json({ error: err.message });
  }
});

router.patch('/settings/platform', authenticate, requirePlatformAdmin, async (req, res) => {
  try {
    const settings = await updatePlatformAiSettings(req.body || {}, { userId: req.user.id });
    writeAuditLogSafe(req, {
      userId: req.user.id,
      action: 'ai.platform_settings',
      resourceType: 'platform_ai_settings',
      resourceId: '1',
      details: {
        enabled: settings.enabled,
        has_key: settings.has_key,
      },
    });
    const teams = await listTeamQuotaRows();
    const full = await getPlatformAiSettings();
    res.json({ ...(await publicPlatformSettingsWithProbe(full)), teams });
  } catch (err) {
    console.error('ai platform settings patch:', err);
    res.status(500).json({ error: err.message });
  }
});

router.get('/settings/team/:teamId', authenticate, async (req, res) => {
  try {
    const { teamId } = req.params;
    if (!(await userCanUseTeam(req.user, teamId))) {
      return res.status(403).json({ error: 'Unauthorized' });
    }
    const full = await getTeamAiSettings(teamId);
    const usage = await getTeamAiUsage(teamId);
    res.json({ ...publicTeamSettings(full), usage });
  } catch (err) {
    console.error('ai team settings:', err);
    res.status(500).json({ error: err.message });
  }
});

router.patch('/settings/team/:teamId', authenticate, async (req, res) => {
  try {
    const { teamId } = req.params;
    if (!(await userCanManageTeamAi(req.user, teamId))) {
      return res.status(403).json({ error: 'Team admin required' });
    }
    const settings = await updateTeamAiSettings(teamId, req.body || {}, {
      userId: req.user.id,
      isSuper: isSuperAdmin(req.user.role),
    });
    writeAuditLogSafe(req, {
      userId: req.user.id,
      action: 'ai.team_settings',
      resourceType: 'team',
      resourceId: teamId,
      details: {
        has_key: settings.has_key,
        monthly_token_quota: settings.monthly_token_quota,
      },
    });
    res.json(settings);
  } catch (err) {
    console.error('ai team settings patch:', err);
    res.status(500).json({ error: err.message });
  }
});

// Lab AI settings (ADR-036 §5): lab Admins edit the key; a Super admin may set the quota only.
router.get('/settings/lab/:labId', authenticate, async (req, res) => {
  try {
    const { labId } = req.params;
    if (!isSuperAdmin(req.user.role) && !(await isOnLab(req.user, labId))) {
      return res.status(403).json({ error: 'Unauthorized' });
    }
    const full = await getLabAiSettings(labId);
    if (!full) return res.status(404).json({ error: 'Lab not found' });
    res.json({ ...publicTeamSettings(full), usage: await getLabAiUsage(labId) });
  } catch (err) {
    console.error('ai lab settings:', err);
    res.status(500).json({ error: err.message });
  }
});

router.patch('/settings/lab/:labId', authenticate, async (req, res) => {
  try {
    const { labId } = req.params;
    const isSuper = isSuperAdmin(req.user.role);
    if (!isSuper && !(await isLabAdmin(req.user, labId))) {
      return res.status(403).json({ error: 'Lab Admin required' });
    }
    const patch = { ...(req.body || {}) };
    if (isSuper) {
      // Super admin sets the platform-credit quota, never a lab's own key.
      delete patch.anthropic_api_key;
      delete patch.clear_anthropic_api_key;
      delete patch.enabled;
    }
    const settings = await updateLabAiSettings(labId, patch, { userId: req.user.id, isSuper });
    writeAuditLogSafe(req, {
      userId: req.user.id,
      action: 'lab.ai_settings.update',
      resourceType: 'lab',
      resourceId: labId,
      details: { has_key: settings.has_key, monthly_token_quota: settings.monthly_token_quota },
    });
    res.json(settings);
  } catch (err) {
    console.error('ai lab settings patch:', err);
    res.status(500).json({ error: err.message });
  }
});

router.get('/conversations', authenticate, async (req, res) => {
  try {
    const rows = await listConversations(req.user.id);
    res.json({ conversations: rows });
  } catch (err) {
    console.error('ai conversations:', err);
    res.status(500).json({ error: err.message });
  }
});

router.post('/conversations', authenticate, async (req, res) => {
  try {
    const conv = await createConversation(req.user.id, { title: req.body?.title });
    res.status(201).json(conv);
  } catch (err) {
    console.error('ai conversations create:', err);
    res.status(500).json({ error: err.message });
  }
});

router.get('/conversations/:id/draft.zip', authenticate, async (req, res) => {
  try {
    const zip = await zipConversationDraft(req.user.id, req.params.id);
    if (zip == null) return res.status(404).json({ error: 'Not found' });
    if (!zip.length) return res.status(404).json({ error: 'No prototype files in this chat.' });
    res.setHeader('Content-Type', 'application/zip');
    res.setHeader('Content-Disposition', 'attachment; filename="w4h-prototype-module.zip"');
    res.send(zip);
  } catch (err) {
    console.error('ai conversation draft zip:', err);
    res.status(500).json({ error: err.message });
  }
});

router.get('/conversations/:id', authenticate, async (req, res) => {
  try {
    const conv = await getConversation(req.user.id, req.params.id);
    if (!conv) return res.status(404).json({ error: 'Not found' });
    res.json(conv);
  } catch (err) {
    console.error('ai conversation get:', err);
    res.status(500).json({ error: err.message });
  }
});

router.patch('/conversations/:id', authenticate, async (req, res) => {
  try {
    const conv = await updateConversation(req.user.id, req.params.id, req.body || {});
    if (!conv) return res.status(404).json({ error: 'Not found' });
    res.json(conv);
  } catch (err) {
    console.error('ai conversation patch:', err);
    res.status(500).json({ error: err.message });
  }
});

router.delete('/conversations/:id', authenticate, async (req, res) => {
  try {
    const ok = await deleteConversation(req.user.id, req.params.id);
    if (!ok) return res.status(404).json({ error: 'Not found' });
    res.json({ ok: true });
  } catch (err) {
    console.error('ai conversation delete:', err);
    res.status(500).json({ error: err.message });
  }
});

router.post('/chat', authenticate, async (req, res) => {
  const started = Date.now();
  const ctx = contextFromBody(req.body);
  let messages = req.body?.messages;

  if (!Array.isArray(messages) || messages.length === 0) {
    return res.status(400).json({ error: 'messages array required' });
  }
  for (const msg of messages) {
    if ((msg.role !== 'user' && msg.role !== 'assistant') || typeof msg.content !== 'string') {
      return res.status(400).json({ error: 'Invalid message format' });
    }
  }
  // Earlier answers are replayed without suggestions or identifiers.
  messages = messages.map((m) => (m.role === 'assistant'
    ? { role: m.role, content: redactPhi(stripSuggestions(m.content)) || '(no answer)' }
    : { role: m.role, content: m.content }));

  const attached = readAttachments(req.body?.attachments);
  if (attached.error) return res.status(400).json({ error: attached.error, code: 'ATTACHMENT_REJECTED' });
  const dumps = readDumpProfiles(req.body?.dump_profiles);
  if (dumps.error) return res.status(400).json({ error: dumps.error, code: 'ATTACHMENT_REJECTED' });
  const { files } = attached;
  const dumpProfiles = dumps.profiles;
  if ((files.length || dumpProfiles.length) && messages[messages.length - 1].role !== 'user') {
    return res.status(400).json({ error: 'Attachments need a question.' });
  }

  let auth;
  try {
    auth = await authorizeAiCall({
      user: req.user,
      teamId: ctx.teamId,
      shell: ctx.shell,
    });
  } catch (err) {
    console.error('ai authorize:', err);
    return res.status(500).json({ error: err.message });
  }

  if (!auth.allowed) {
    return res.status(auth.status || 403).json({ error: auth.error || 'AI not available', empty: auth.empty });
  }

  // Always on: no setting or role skips this (ADR-014). Matched text goes back to its author
  // only; usage and audit records hold reason names, never the text.
  const phi = reviewPhi(messages, [
    ...files,
    ...dumpProfiles.map((p) => ({ name: p.name, text: dumpProfileText(p) })),
  ]);
  const reasonsOf = (found) => [...new Set(found.map((f) => f.reason))];
  if (phi.clear.length) {
    recordUsageEventSafe({
      userId: req.user.id,
      eventType: 'ai.chat_blocked',
      durationMs: Date.now() - started,
      metadata: { reasons: reasonsOf(phi.clear), team_id: ctx.teamId, route: ctx.route },
    });
    return res.status(400).json({
      error: 'Not sent: this contains an identifier. Remove it and try again.',
      code: 'PHI_BLOCKED',
      reasons: reasonsOf(phi.clear),
      findings: phi.clear,
    });
  }
  if (phi.unclear.length && req.body?.confirm_not_phi !== true) {
    return res.status(400).json({
      error: 'Not sent yet: this may contain PHI. Check the text below.',
      code: 'PHI_REVIEW',
      reasons: reasonsOf(phi.unclear),
      findings: phi.unclear,
    });
  }
  if (phi.unclear.length) {
    writeAuditLogSafe(req, {
      userId: req.user.id,
      action: 'ai.chat_phi_confirmed',
      resourceType: 'ai_chat',
      details: { reasons: reasonsOf(phi.unclear), team_id: ctx.teamId },
    });
  }

  let system;
  try {
    system = await buildSystemPrompt({
      shell: ctx.shell,
      route: ctx.route,
      role: req.user.role,
      user: req.user,
      teamId: ctx.teamId,
      teamName: ctx.teamName,
      projectId: ctx.projectId,
      datasetId: ctx.datasetId,
      docSlug: ctx.docSlug,
      contributionSlug: ctx.contributionSlug,
      previousContext: ctx.previousContext,
    });
  } catch (err) {
    console.error('ai chat prompt:', err);
    return res.status(500).json({ error: err.message || 'Chat error' });
  }

  // Dev only (AI_DEV_PROVIDER=claude-code): authorizeAiCall marked this call for the
  // developer's Claude Code sign-in instead of an Anthropic API key.
  const useClaudeCodeDev = auth.billingSource === DEV_BILLING_SOURCE;
  const createMessage = useClaudeCodeDev ? createClaudeCodeDevMessage : createClaudeMessage;
  const streamMessage = useClaudeCodeDev ? streamClaudeCodeDevMessage : streamClaudeMessage;

  const requestedModel = String(req.body?.model || '').trim();
  // Auto: the API picks a model for this question (lib/ai/auto-model.js); the reply says which.
  let model = requestedModel || auth.model;
  let autoOut = {};
  if (requestedModel === AUTO_MODEL) {
    const picked = pickAutoModel({
      models: await listChatModels(auth.apiKey, auth.model),
      defaultModel: auth.model,
      agent: req.body?.agent !== false,
      messages,
      files: files.length,
      profiles: dumpProfiles.length,
    });
    model = picked.model;
    autoOut = { auto: true, auto_reason: picked.reason };
  } else if (requestedModel && !(await isAllowedChatModel(requestedModel, auth.apiKey, auth.model))) {
    return res.status(400).json({ error: 'That model is not available.' });
  }
  const effort = resolveChatEffort(req.body?.effort);
  if (effort === false) {
    return res.status(400).json({ error: 'That effort level is not available.' });
  }

  const modelMessages = withDumpProfiles(withAttachments(messages, files), dumpProfiles);
  const claudeArgs = {
    apiKey: auth.apiKey,
    model,
    effort: effort || undefined,
    system,
    messages: modelMessages,
    maxTokens: 4096,
  };

  const errorBody = (err) => publicChatError(err, {
    keyScope: auth.keyScope,
    // Dev provider errors (sign in, npm install) are for the developer reading them.
    isSuper: isSuperAdmin(req.user.role) || useClaudeCodeDev,
  });

  const recordTurn = (reply, conv, extra = {}) => recordUsageEventSafe({
    userId: req.user.id,
    eventType: 'ai.chat',
    durationMs: Date.now() - started,
    metadata: {
      team_id: ctx.teamId,
      billing_source: auth.billingSource,
      key_scope: auth.keyScope,
      model: reply.model, ...autoOut,
      effort: effort || null,
      input_tokens: reply.usage.input_tokens,
      output_tokens: reply.usage.output_tokens,
      conversation_id: conv?.id,
      ...extra,
    },
  });

  const saveTurn = (text) => {
    const lastUser = [...messages].reverse().find((m) => m.role === 'user')?.content || '';
    return appendTurn(req.user.id, req.body.conversation_id, {
      userContent: lastUser,
      assistantContent: text,
      messages: [...messages, { role: 'assistant', content: text }],
    });
  };

  const persistAndRecord = async (reply, extra) => {
    const conv = await saveTurn(reply.text);
    recordTurn(reply, conv, extra);
    return conv;
  };

  // Agent mode (ADR-034): tools run as this user, inside the project they are looking at.
  // Ask mode (body.agent === false) is Q&A only — no tools. Not in the Platform Admin shell.
  // On the dev Claude Code path, Claude Code runs the loop with the same W4H tools.
  const wantAgent = req.body?.agent !== false;
  const agentRunner = useClaudeCodeDev ? runClaudeCodeDevAgent : runAgent;
  if (agentEnabled() && wantAgent && ctx.shell === 'app') {
    let projectId = null;
    if (ctx.projectId) {
      const pid = await resolveProjectId(ctx.projectId).catch(() => null);
      if (pid && (await canReadProject(pid, req.user))) projectId = pid;
    }
    const agentCtx = {
      user: req.user,
      projectId,
      datasetId: projectId ? ctx.datasetId : null,
      conversationId: req.body?.conversation_id || null,
      teamId: ctx.teamId || null,
      req,
      generatedBy: 'ai',
      model,
    };
    const agentExtra = (reply) => ({
      agent: true,
      steps: reply.steps.length,
      tools: [...new Set(reply.steps.map((s) => s.name))],
      project_id: projectId ? String(projectId) : null,
    });
    const agentArgs = { apiKey: auth.apiKey, model, effort: effort || undefined, system, messages: modelMessages, ctx: agentCtx };

    if (!ctx.stream) {
      try {
        const reply = await agentRunner(agentArgs);
        const conv = await persistAndRecord(reply, agentExtra(reply));
        res.json({
          reply: reply.text,
          conversation: conv,
          model: reply.model, ...autoOut,
          usage: reply.usage,
          steps: reply.steps,
          artifacts: reply.artifacts,
        });
      } catch (err) {
        console.error('ai agent:', err);
        res.status(err.status === 429 ? 429 : 502).json(errorBody(err));
      }
      return;
    }

    res.setHeader('Content-Type', 'text/event-stream');
    res.setHeader('Cache-Control', 'no-cache, no-transform');
    res.setHeader('Connection', 'keep-alive');
    res.setHeader('X-Accel-Buffering', 'no');
    res.flushHeaders?.();
    const abortController = new AbortController();
    res.on('close', () => {
      if (!res.writableFinished) abortController.abort();
    });
    const send = (event) => {
      if (!res.writableEnded && !res.destroyed) res.write(`data: ${JSON.stringify(event)}\n\n`);
    };
    const doneSteps = [];
    try {
      let streamedText = false;
      const reply = await agentRunner({
        ...agentArgs,
        signal: abortController.signal,
        onDelta: (text) => {
          streamedText = true;
          send({ type: 'delta', text });
        },
        onThinking: (text) => send({ type: 'thinking', text }),
        onEvent: (e) => {
          if (e.type === 'tool_end') doneSteps.push(e);
          send(e);
        },
      });
      if (reply.text && !streamedText) send({ type: 'delta', text: reply.text });
      const conv = await persistAndRecord(reply, agentExtra(reply));
      send({ type: 'done', conversation: conv, model: reply.model, ...autoOut, usage: reply.usage, steps: reply.steps });
    } catch (err) {
      if (abortController.signal.aborted) {
        const usage = { input_tokens: estimateTokens(system), output_tokens: 0 };
        recordTurn({ model, usage }, null, {
          stopped: true, usage_estimated: true, agent: true, steps: doneSteps.length,
        });
      } else {
        console.error('ai agent stream:', err);
        send({ type: 'error', ...errorBody(err) });
      }
    } finally {
      res.end();
    }
    return;
  }

  if (!ctx.stream) {
    try {
      const reply = await createMessage(claudeArgs);
      const conv = await persistAndRecord(reply);
      res.json({
        reply: reply.text,
        conversation: conv,
        model: reply.model, ...autoOut,
        usage: reply.usage,
      });
    } catch (err) {
      console.error('ai chat:', err);
      // 502, not the provider's 401/403: those would read as the user's own session failing.
      res.status(err.status === 429 ? 429 : 502).json(errorBody(err));
    }
    return;
  }

  // Streaming (SSE) path — same auth/PHI gate above, same persistence/usage
  // accounting below, only the transport to the client differs.
  res.setHeader('Content-Type', 'text/event-stream');
  res.setHeader('Cache-Control', 'no-cache, no-transform');
  res.setHeader('Connection', 'keep-alive');
  res.setHeader('X-Accel-Buffering', 'no'); // disable nginx/proxy response buffering
  res.flushHeaders?.();

  const abortController = new AbortController();
  // res, not req: on Node >=16 req 'close' fires as soon as the POST body is read,
  // which would abort the upstream Claude call immediately.
  res.on('close', () => {
    if (!res.writableFinished) abortController.abort();
  });

  const send = (event) => {
    if (!res.writableEnded && !res.destroyed) res.write(`data: ${JSON.stringify(event)}\n\n`);
  };

  let partial = '';
  let partialInputTokens = 0;
  // Stopped by the user: keep what they saw, and still count it. Claude bills a stopped
  // answer, so skipping this would let Stop bypass the team quota.
  const recordStopped = async () => {
    const text = stripSuggestions(partial);
    const usage = {
      input_tokens: partialInputTokens
        || estimateTokens(system + modelMessages.map((m) => m.content).join('')),
      output_tokens: estimateTokens(partial),
    };
    let conv = null;
    try {
      if (text) conv = await saveTurn(`${text}\n\n_Stopped._`);
    } finally {
      recordTurn({ model, usage }, conv, { stopped: true, usage_estimated: true });
    }
  };

  let completed = false;
  try {
    const reply = await streamMessage({
      ...claudeArgs,
      onDelta: (text) => {
        partial += text;
        send({ type: 'delta', text });
      },
      onThinking: (text) => send({ type: 'thinking', text }),
      onUsage: (usage) => { partialInputTokens = usage.input_tokens; },
      signal: abortController.signal,
    });
    completed = true;
    const conv = await persistAndRecord(reply);
    send({
      type: 'done',
      conversation: conv,
      model: reply.model, ...autoOut,
      usage: reply.usage,
    });
  } catch (err) {
    if (abortController.signal.aborted && !completed) {
      await recordStopped().catch((e) => console.error('ai chat stopped turn:', e));
    } else {
      console.error('ai chat stream:', err);
      send({ type: 'error', ...errorBody(err) });
    }
  } finally {
    res.end();
  }
});

export default router;
