/** Timed test sessions for pilot evaluation (ADR-031 §8). */
import { query } from '../db.js';

export const TEST_TASKS = [
  { key: 'setup_email', label: 'Set up email' },
  { key: 'create_project', label: 'Create a project' },
  { key: 'import_data', label: 'Import data' },
  { key: 'chart_signal', label: 'Chart a signal' },
  { key: 'run_analysis', label: 'Run an analysis' },
  { key: 'invite_person', label: 'Invite someone' },
  { key: 'free_use', label: 'Other / free use' },
];
const KEYS = new Set(TEST_TASKS.map((t) => t.key));
const TIMEOUT = "interval '4 hours'";
const COLS = 'id, task_key, started_at, ended_at, end_reason';

/** A forgotten session ends at the time limit, not whenever someone next looks. */
export async function timeOutStale(run = query) {
  await run(`UPDATE w4h.test_sessions SET ended_at = started_at + ${TIMEOUT}, end_reason = 'timed_out'
             WHERE ended_at IS NULL AND started_at < now() - ${TIMEOUT}`);
}

export async function currentSession(userId, run = query) {
  await timeOutStale(run);
  const r = await run(`SELECT ${COLS} FROM w4h.test_sessions WHERE user_id = $1 AND ended_at IS NULL`, [userId]);
  return r.rows[0] || null;
}

export async function startSession(userId, taskKey, run = query) {
  if (!KEYS.has(taskKey)) return { ok: false, status: 400, error: 'Choose a task from the list' };
  await timeOutStale(run);
  const r = await run(
    `INSERT INTO w4h.test_sessions (user_id, task_key) VALUES ($1, $2)
     ON CONFLICT (user_id) WHERE ended_at IS NULL DO NOTHING RETURNING ${COLS}`,
    [userId, taskKey]
  );
  if (!r.rows.length) return { ok: false, status: 409, error: 'A test is already running' };
  return { ok: true, session: r.rows[0] };
}

export async function endSession(userId, reason, run = query) {
  if (!['completed', 'abandoned'].includes(reason)) return { ok: false, status: 400, error: 'Invalid end reason' };
  await timeOutStale(run);
  const r = await run(
    `UPDATE w4h.test_sessions SET ended_at = now(), end_reason = $2
     WHERE user_id = $1 AND ended_at IS NULL RETURNING ${COLS}`,
    [userId, reason]
  );
  if (!r.rows.length) return { ok: false, status: 409, error: 'No test is running' };
  return { ok: true, session: r.rows[0] };
}
