import { query } from '../../db.js';
import { encryptUserApiKey, decryptUserApiKey } from '../utils/apiKeyCrypto.js';
import { isSuperAdmin } from '../utils/user.js';
import { isLabAdmin, labIdForTeam } from '../labs.js';
import { inspectAnthropicKey, listChatModels, CLAUDE_EFFORT_LEVELS } from './claude.js';
import { applyClaudeCodeDevAuth, claudeCodeDevEnabled } from './claude-code-dev.js';
import { aiProvider, aiServerHost, isLocalAi, localApiKey, localModelIds } from './provider.js';

export const DEFAULT_MODEL = 'claude-haiku-4-5-20251001';
export const DEFAULT_TEAM_QUOTA = 250_000;
export const BILLING = Object.freeze({
  BYOK: 'byok',
  QUOTA: 'quota',
});

function maskKey(plaintext, prefix) {
  if (prefix) return prefix;
  const key = String(plaintext || '').trim();
  if (!key) return null;
  const last = key.slice(-4);
  const head = key.slice(0, 7);
  return `${head}…${last}`;
}

function prefixFromKey(plaintext) {
  const key = String(plaintext || '').trim();
  if (!key) return null;
  return maskKey(key);
}

export async function getPlatformAiSettings() {
  const res = await query(
    `SELECT enabled, anthropic_api_key_encrypted, anthropic_key_prefix, model,
            default_monthly_token_quota, updated_at, updated_by
     FROM w4h.platform_ai_settings WHERE id = 1`
  );
  const row = res.rows[0] || {};
  const envKey = String(process.env.ANTHROPIC_API_KEY || '').trim();
  const stored = decryptUserApiKey(row.anthropic_api_key_encrypted);
  const local = isLocalAi();
  // Local model server (provider.js): never send an Anthropic key there.
  const apiKey = local ? localApiKey() : (stored || envKey || null);
  const localIds = local ? localModelIds() : [];
  const savedModel = row.model || DEFAULT_MODEL;
  return {
    enabled: row.enabled !== false,
    model: local ? (localIds.includes(savedModel) ? savedModel : (localIds[0] || savedModel)) : savedModel,
    default_monthly_token_quota: row.default_monthly_token_quota ?? DEFAULT_TEAM_QUOTA,
    has_key: !!apiKey,
    key_prefix: local ? null : (row.anthropic_key_prefix || (apiKey ? prefixFromKey(apiKey) : null)),
    apiKey,
    key_source: local ? 'local' : stored ? 'db' : envKey ? 'env' : null,
    updated_at: row.updated_at || null,
    updated_by: row.updated_by || null,
  };
}

export async function updatePlatformAiSettings(patch, { userId } = {}) {
  const current = await getPlatformAiSettings();
  const enabled = patch.enabled != null ? !!patch.enabled : current.enabled;
  const model = String(patch.model || current.model || DEFAULT_MODEL).trim() || DEFAULT_MODEL;
  const quota = patch.default_monthly_token_quota != null
    ? Number(patch.default_monthly_token_quota)
    : current.default_monthly_token_quota;

  let enc = undefined;
  let prefix = undefined;
  if (patch.clear_anthropic_api_key) {
    enc = null;
    prefix = null;
  } else if (Object.prototype.hasOwnProperty.call(patch, 'anthropic_api_key')) {
    const key = String(patch.anthropic_api_key || '').trim();
    if (key) {
      enc = encryptUserApiKey(key);
      prefix = prefixFromKey(key);
    }
  }

  await query(
    `INSERT INTO w4h.platform_ai_settings (
       id, enabled, model, default_monthly_token_quota, updated_at, updated_by
     ) VALUES (1, $1, $2, $3, NOW(), $4)
     ON CONFLICT (id) DO UPDATE SET
       enabled = EXCLUDED.enabled,
       model = EXCLUDED.model,
       default_monthly_token_quota = EXCLUDED.default_monthly_token_quota,
       updated_at = NOW(),
       updated_by = EXCLUDED.updated_by`,
    [enabled, model, Number.isFinite(quota) ? quota : null, userId || null]
  );

  if (enc !== undefined) {
    await query(
      `UPDATE w4h.platform_ai_settings
       SET anthropic_api_key_encrypted = $1, anthropic_key_prefix = $2
       WHERE id = 1`,
      [enc, prefix]
    );
  }
  return publicPlatformSettings(await getPlatformAiSettings());
}

export function publicPlatformSettings(full) {
  return {
    enabled: full.enabled,
    model: full.model,
    default_monthly_token_quota: full.default_monthly_token_quota,
    has_key: full.has_key,
    key_prefix: full.key_prefix,
    key_source: full.key_source,
    updated_at: full.updated_at,
    provider: aiProvider(),
    local_server: aiServerHost(),
  };
}

/** Settings payload: stored fields plus a live Anthropic probe. */
export async function publicPlatformSettingsWithProbe(full) {
  const inspect = await inspectAnthropicKey(full.apiKey, { force: true });
  return {
    ...publicPlatformSettings(full),
    key_status: inspect.status,
    key_status_detail: inspect.detail,
    models: inspect.models,
  };
}

/*
 * AI key, quota and usage are per lab (ADR-036). Chat still names a team (the active team or the
 * project's team); every team-based entry point below resolves that team to its lab. Usage events
 * keep `metadata.team_id`, so lab usage is the sum over the lab's teams.
 */

export async function ensureLabAiSettings(labId) {
  await query(
    `INSERT INTO w4h.lab_ai_settings (lab_id)
     VALUES ($1::uuid)
     ON CONFLICT (lab_id) DO NOTHING`,
    [labId]
  );
}

export async function getLabAiSettings(labId) {
  if (!labId) return null;
  await ensureLabAiSettings(labId);
  const res = await query(
    `SELECT l.name AS lab_name, s.enabled, s.anthropic_api_key_encrypted, s.anthropic_key_prefix,
            s.monthly_token_quota, s.updated_at, s.updated_by
     FROM w4h.lab_ai_settings s
     JOIN w4h.labs l ON l.id = s.lab_id
     WHERE s.lab_id = $1::uuid`,
    [labId]
  );
  const row = res.rows[0];
  if (!row) return null;
  const apiKey = decryptUserApiKey(row.anthropic_api_key_encrypted);
  const platform = await getPlatformAiSettings();
  return {
    lab_id: labId,
    lab_name: row.lab_name,
    // Older clients read team_* names.
    team_id: labId,
    team_name: row.lab_name,
    enabled: row.enabled !== false,
    has_key: !!apiKey,
    key_prefix: row.anthropic_key_prefix || (apiKey ? prefixFromKey(apiKey) : null),
    apiKey,
    monthly_token_quota: row.monthly_token_quota ?? platform.default_monthly_token_quota,
    quota_is_override: row.monthly_token_quota != null,
    updated_at: row.updated_at,
  };
}

export async function getTeamAiSettings(teamId) {
  return getLabAiSettings(await labIdForTeam(teamId));
}

export function publicTeamSettings(full) {
  if (!full) return null;
  return {
    lab_id: full.lab_id,
    lab_name: full.lab_name,
    team_id: full.team_id,
    team_name: full.team_name,
    enabled: full.enabled,
    has_key: full.has_key,
    key_prefix: full.key_prefix,
    monthly_token_quota: full.monthly_token_quota,
    quota_is_override: full.quota_is_override,
    updated_at: full.updated_at,
    billing_source: full.has_key ? BILLING.BYOK : BILLING.QUOTA,
    // ADR-034 A1: with a local model server the lab key is kept but not used.
    provider: aiProvider(),
  };
}

export async function updateLabAiSettings(labId, patch, { userId, isSuper } = {}) {
  await ensureLabAiSettings(labId);
  const current = await getLabAiSettings(labId);
  const enabled = patch.enabled != null ? !!patch.enabled : current.enabled;

  const sets = ['enabled = $2', 'updated_at = NOW()', 'updated_by = $3'];
  const values = [labId, enabled, userId || null];
  let p = 4;

  if (isSuper && Object.prototype.hasOwnProperty.call(patch, 'monthly_token_quota')) {
    const q = patch.monthly_token_quota == null || patch.monthly_token_quota === ''
      ? null
      : Number(patch.monthly_token_quota);
    sets.push(`monthly_token_quota = $${p++}`);
    values.push(Number.isFinite(q) ? q : null);
  }

  if (patch.clear_anthropic_api_key) {
    sets.push(`anthropic_api_key_encrypted = $${p++}`);
    values.push(null);
    sets.push(`anthropic_key_prefix = $${p++}`);
    values.push(null);
  } else if (Object.prototype.hasOwnProperty.call(patch, 'anthropic_api_key')) {
    const key = String(patch.anthropic_api_key || '').trim();
    if (key) {
      sets.push(`anthropic_api_key_encrypted = $${p++}`);
      values.push(encryptUserApiKey(key));
      sets.push(`anthropic_key_prefix = $${p++}`);
      values.push(prefixFromKey(key));
    }
  }

  await query(
    `UPDATE w4h.lab_ai_settings SET ${sets.join(', ')} WHERE lab_id = $1::uuid`,
    values
  );
  return publicTeamSettings(await getLabAiSettings(labId));
}

export async function updateTeamAiSettings(teamId, patch, opts = {}) {
  return updateLabAiSettings(await labIdForTeam(teamId), patch, opts);
}

export async function userCanUseTeam(user, teamId) {
  if (!teamId) return isSuperAdmin(user?.role);
  if (isSuperAdmin(user?.role)) return true;
  const res = await query(
    `SELECT 1 FROM w4h.team_members WHERE team_id = $1::uuid AND user_id = $2 LIMIT 1`,
    [teamId, user?.id]
  );
  return res.rowCount > 0;
}

export async function userCanManageTeamAi(user, teamId) {
  return isLabAdmin(user, await labIdForTeam(teamId));
}

async function tokensUsedThisMonth(labId, billingSource = BILLING.QUOTA) {
  const res = await query(
    `SELECT COALESCE(SUM(
        COALESCE((metadata->>'input_tokens')::int, 0)
        + COALESCE((metadata->>'output_tokens')::int, 0)
      ), 0)::int AS used
     FROM w4h.usage_events
     WHERE event_type = 'ai.chat'
       AND metadata->>'billing_source' = $1
       AND metadata->>'team_id' IN (SELECT id::text FROM w4h.teams WHERE lab_id = $2::uuid)
       AND timestamp >= date_trunc('month', NOW())`,
    [billingSource, String(labId)]
  );
  return res.rows[0]?.used || 0;
}

export async function getLabQuotaSnapshot(labId) {
  const lab = await getLabAiSettings(labId);
  const platform = await getPlatformAiSettings();
  const used = labId ? await tokensUsedThisMonth(labId) : 0;
  const byokUsed = labId ? await tokensUsedThisMonth(labId, BILLING.BYOK) : 0;
  const limit = lab?.monthly_token_quota ?? platform.default_monthly_token_quota;
  return {
    used,
    byok_used: byokUsed,
    limit,
    remaining: limit == null ? null : Math.max(0, Number(limit) - used),
    billing_source: lab?.has_key ? BILLING.BYOK : BILLING.QUOTA,
  };
}

export async function getTeamQuotaSnapshot(teamId) {
  return getLabQuotaSnapshot(await labIdForTeam(teamId));
}

/** This month's chat for the lab: per person and per team (ADR-036 §5). */
export async function getLabAiUsage(labId) {
  const lab = await getLabAiSettings(labId);
  const snapshot = await getLabQuotaSnapshot(labId);
  const byokUsed = labId ? await tokensUsedThisMonth(labId, BILLING.BYOK) : 0;
  const members = await query(
    `WITH people AS (
       SELECT lm.user_id, 'team_admin' AS role FROM w4h.lab_members lm WHERE lm.lab_id = $1::uuid
       UNION
       SELECT tm.user_id, 'member' FROM w4h.team_members tm
       JOIN w4h.teams t ON t.id = tm.team_id
       WHERE t.lab_id = $1::uuid
         AND NOT EXISTS (SELECT 1 FROM w4h.lab_members x WHERE x.lab_id = $1::uuid AND x.user_id = tm.user_id)
     )
     SELECT u.id, u.name, u.email, p.role,
            COUNT(e.id)::int AS calls,
            COALESCE(SUM(COALESCE((e.metadata->>'input_tokens')::int, 0)), 0)::int AS input_tokens,
            COALESCE(SUM(COALESCE((e.metadata->>'output_tokens')::int, 0)), 0)::int AS output_tokens
     FROM people p
     JOIN w4h.users u ON u.id = p.user_id
     LEFT JOIN w4h.usage_events e
       ON e.user_id = u.id
      AND e.event_type = 'ai.chat'
      AND e.metadata->>'team_id' IN (SELECT id::text FROM w4h.teams WHERE lab_id = $1::uuid)
      AND e.timestamp >= date_trunc('month', NOW())
     GROUP BY u.id, u.name, u.email, p.role
     ORDER BY (COALESCE(SUM(COALESCE((e.metadata->>'input_tokens')::int, 0)), 0)
             + COALESCE(SUM(COALESCE((e.metadata->>'output_tokens')::int, 0)), 0)) DESC,
              u.name ASC`,
    [String(labId)]
  );
  const teams = await query(
    `SELECT t.id, t.name,
            COUNT(e.id)::int AS calls,
            COALESCE(SUM(COALESCE((e.metadata->>'input_tokens')::int, 0)
                       + COALESCE((e.metadata->>'output_tokens')::int, 0)), 0)::int AS tokens
     FROM w4h.teams t
     LEFT JOIN w4h.usage_events e
       ON e.event_type = 'ai.chat'
      AND e.metadata->>'team_id' = t.id::text
      AND e.timestamp >= date_trunc('month', NOW())
     WHERE t.lab_id = $1::uuid
     GROUP BY t.id, t.name
     ORDER BY t.name ASC`,
    [String(labId)]
  );

  return {
    lab_id: labId,
    lab_name: lab?.lab_name || null,
    team_id: labId,
    team_name: lab?.lab_name || null,
    has_key: !!lab?.has_key,
    key_prefix: lab?.key_prefix || null,
    billing_source: lab?.has_key ? BILLING.BYOK : BILLING.QUOTA,
    teams: teams.rows.map((t) => ({ team_id: t.id, name: t.name, calls: t.calls, tokens: t.tokens })),
    platform_credits: {
      used: snapshot.used,
      limit: snapshot.limit,
      remaining: snapshot.remaining,
    },
    team_key_used: byokUsed,
    members: members.rows.map((r) => ({
      user_id: r.id,
      name: r.name,
      email: r.email,
      role: r.role,
      calls: r.calls,
      input_tokens: r.input_tokens,
      output_tokens: r.output_tokens,
      tokens: (r.input_tokens || 0) + (r.output_tokens || 0),
    })),
  };
}

export async function getTeamAiUsage(teamId) {
  return getLabAiUsage(await labIdForTeam(teamId));
}

/** Platform Settings list: one row per lab. `team_id` carries the lab id for older clients. */
export async function listTeamQuotaRows() {
  const platform = await getPlatformAiSettings();
  const teams = await query(
    `SELECT l.id, l.name, l.slug,
            (s.anthropic_api_key_encrypted IS NOT NULL AND s.anthropic_api_key_encrypted <> '') AS has_key,
            s.monthly_token_quota,
            COALESCE(s.enabled, true) AS enabled
     FROM w4h.labs l
     LEFT JOIN w4h.lab_ai_settings s ON s.lab_id = l.id
     WHERE EXISTS (SELECT 1 FROM w4h.teams t WHERE t.lab_id = l.id AND t.status = 'active')
     ORDER BY l.name`
  );

  const usage = await query(
    `SELECT t.lab_id AS team_id,
            e.metadata->>'billing_source' AS billing_source,
            COALESCE(SUM(
              COALESCE((e.metadata->>'input_tokens')::int, 0)
              + COALESCE((e.metadata->>'output_tokens')::int, 0)
            ), 0)::int AS used
     FROM w4h.usage_events e
     JOIN w4h.teams t ON t.id::text = e.metadata->>'team_id'
     WHERE e.event_type = 'ai.chat'
       AND e.timestamp >= date_trunc('month', NOW())
     GROUP BY 1, 2`
  );
  const usedQuota = new Map();
  const usedByok = new Map();
  for (const r of usage.rows) {
    const id = String(r.team_id || '');
    if (r.billing_source === BILLING.BYOK) usedByok.set(id, r.used);
    else usedQuota.set(id, r.used);
  }

  return teams.rows.map((t) => {
    const id = String(t.id);
    const limit = t.monthly_token_quota ?? platform.default_monthly_token_quota;
    const used = usedQuota.get(id) || 0;
    return {
      lab_id: t.id,
      team_id: t.id,
      name: t.name,
      slug: t.slug,
      has_byok: !!t.has_key,
      enabled: t.enabled !== false,
      monthly_token_quota: limit,
      used,
      used_byok: usedByok.get(id) || 0,
      remaining: limit == null ? null : Math.max(0, Number(limit) - used),
    };
  });
}

/**
 * Resolve Anthropic key: team BYOK first, else Super-admin provisioned platform key + team quota.
 */
/** Key/quota authorization; in dev, AI_DEV_PROVIDER=claude-code may lift key and quota denials (claude-code-dev.js). */
export async function authorizeAiCall({ user, teamId, shell }) {
  const auth = await authorizeAiCallWithKeys({ user, teamId, shell });
  if (!claudeCodeDevEnabled()) return auth;
  return applyClaudeCodeDevAuth(auth);
}

async function authorizeAiCallWithKeys({ user, teamId, shell }) {
  const platform = await getPlatformAiSettings();
  if (!platform.enabled) {
    return { allowed: false, status: 403, error: 'AI chat is disabled on this platform.' };
  }

  const adminShell = shell === 'admin' && isSuperAdmin(user?.role);
  if (adminShell) {
    if (!platform.apiKey) {
      return {
        allowed: false,
        status: 503,
        error: 'No platform Claude key is configured. Add one in Settings.',
        empty: true,
      };
    }
    return {
      allowed: true,
      apiKey: platform.apiKey,
      billingSource: BILLING.QUOTA,
      model: platform.model,
      teamId: null,
      keyScope: 'platform',
    };
  }

  if (!teamId) {
    return {
      allowed: false,
      status: 400,
      error: 'Select a team to use AI chat, or ask a Super admin to configure a platform key.',
      empty: true,
    };
  }

  if (!(await userCanUseTeam(user, teamId))) {
    return { allowed: false, status: 403, error: 'You are not a member of this team.' };
  }

  const team = await getTeamAiSettings(teamId);
  if (!team?.enabled) {
    return { allowed: false, status: 403, error: 'AI chat is turned off for this lab.' };
  }

  // A lab's Anthropic key is never sent to a local model server; local calls use the platform path.
  if (team.apiKey && !isLocalAi()) {
    return {
      allowed: true,
      apiKey: team.apiKey,
      billingSource: BILLING.BYOK,
      model: platform.model,
      teamId,
      keyScope: 'team',
    };
  }

  if (!platform.apiKey) {
    return {
      allowed: false,
      status: 503,
      empty: true,
      error: 'No Claude API key is available. An Admin can add the lab Anthropic key in Lab settings, or a Super admin can provision a platform key with a per-lab quota.',
    };
  }

  const quota = await getTeamQuotaSnapshot(teamId);
  // A local model costs nothing per token: usage is still recorded, but the quota does not block.
  if (!isLocalAi() && quota.limit != null && quota.used >= Number(quota.limit)) {
    return {
      allowed: false,
      status: 429,
      error: 'This lab has used its provisioned AI token quota for the month. Ask a Super admin to raise the quota, or add a lab Anthropic key in Lab settings.',
      quota,
    };
  }

  return {
    allowed: true,
    apiKey: platform.apiKey,
    billingSource: BILLING.QUOTA,
    model: platform.model,
    teamId,
    keyScope: 'platform',
    quota,
  };
}

export async function getAiStatus({ user, teamId, shell }) {
  const auth = await authorizeAiCall({ user, teamId, shell });
  const platform = await getPlatformAiSettings();
  let team = null;
  let quota = null;
  if (teamId && (isSuperAdmin(user?.role) || await userCanUseTeam(user, teamId))) {
    team = publicTeamSettings(await getTeamAiSettings(teamId));
    quota = await getTeamQuotaSnapshot(teamId);
  }
  return {
    available: !!auth.allowed,
    empty: !!auth.empty,
    error: auth.allowed ? null : auth.error,
    status: auth.status || (auth.allowed ? 200 : 403),
    key_scope: auth.keyScope || null,
    billing_source: auth.billingSource || null,
    model: platform.model,
    models: await listChatModels(auth.apiKey || platform.apiKey, platform.model),
    efforts: CLAUDE_EFFORT_LEVELS,
    team,
    quota,
    platform_enabled: platform.enabled,
    provider: aiProvider(),
    local_server: aiServerHost(),
    can_manage_team: teamId ? await userCanManageTeamAi(user, teamId) : false,
    can_manage_platform: isSuperAdmin(user?.role),
  };
}
