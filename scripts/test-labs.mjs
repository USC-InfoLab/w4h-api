#!/usr/bin/env node
/**
 * Labs (ADR-036) against a SCRATCH database: schema backfill from team-only data, then the HTTP
 * flows. Run the API on the scratch database first, then:
 *
 *   W4H_API_BASE=http://127.0.0.1:2099 \
 *   W4H_TEST_PSQL='psql -h 127.0.0.1 -p 5434 -U postgres -d w4h_labs_scratch -tAc' \
 *   node scripts/test-labs.mjs
 *
 * Asserts: every legacy team became a lab with its team_admins as lab Admins and its AI key moved;
 * a second team in a lab copies the lab's Admins; invite Admin to a lab covers every team;
 * promoting on a team roster makes a lab Admin; the last Admin cannot be removed; a removed Admin
 * loses team_admin on every team; logo type/size checks; move team needs Admin of both labs;
 * session lists labs; lab AI usage sums the lab's teams.
 */
import assert from 'node:assert/strict';
import { execSync } from 'node:child_process';
import bcrypt from 'bcrypt';

const BASE = (process.env.W4H_API_BASE || 'http://127.0.0.1:2099').replace(/\/$/, '');
const PSQL = process.env.W4H_TEST_PSQL || '';
assert.ok(PSQL, 'W4H_TEST_PSQL is required');

const shq = (v) => `'${v.replace(/'/g, `'\\''`)}'`;
const sql = (q) => execSync(`${PSQL} ${shq(q)}`, { encoding: 'utf8' }).trim();
let passed = 0;
const ok = (cond, msg) => { assert.ok(cond, msg); passed += 1; };
const eq = (a, b, msg) => { assert.deepEqual(a, b, msg); passed += 1; };

async function call(method, path, { body, token } = {}) {
  const res = await fetch(`${BASE}${path}`, {
    method,
    headers: { 'content-type': 'application/json', ...(token ? { authorization: `Bearer ${token}` } : {}) },
    body: body ? JSON.stringify(body) : undefined,
  });
  const text = await res.text();
  let json = null;
  try { json = JSON.parse(text); } catch { /* not JSON */ }
  return { status: res.status, json, text, headers: res.headers };
}

const stamp = Date.now();
const pw = `Labs-${stamp}-aA1!`;
const hash = bcrypt.hashSync(pw, 4);
const mkUser = (tag) => sql(
  `INSERT INTO w4h.users (name, email, password, role, status) VALUES ('${tag}', '${tag}-${stamp}@example.org', '${hash}', 'project_user', 'active') RETURNING id`
).split('\n')[0];
const emailOf = (tag) => `${tag}-${stamp}@example.org`;
async function login(tag) {
  const r = await call('POST', '/users/login', { body: { email: emailOf(tag), password: pw } });
  assert.ok(r.json?.token, `login ${tag}: ${r.text}`);
  return r.json;
}
const adminTeams = (userId) => sql(
  `SELECT count(*) FROM w4h.team_members WHERE user_id = ${userId} AND role = 'team_admin'`
);

// --- Backfill (the API start already applied schema.sql once; these rows mimic a pre-lab install).
const pi = mkUser('pi');
const co = mkUser('co');
const stu = mkUser('stu');
const other = mkUser('other');
const tA = sql(`INSERT INTO w4h.teams (slug, name) VALUES ('legacy-a-${stamp}', 'Legacy A') RETURNING id`).split('\n')[0];
const tB = sql(`INSERT INTO w4h.teams (slug, name) VALUES ('legacy-b-${stamp}', 'Legacy B') RETURNING id`).split('\n')[0];
sql(`UPDATE w4h.teams SET lab_id = NULL WHERE id IN ('${tA}', '${tB}')`);
sql(`INSERT INTO w4h.team_members (team_id, user_id, role) VALUES
  ('${tA}', ${pi}, 'team_admin'), ('${tA}', ${stu}, 'member'), ('${tB}', ${other}, 'team_admin')`);
sql(`INSERT INTO w4h.team_ai_settings (team_id, anthropic_api_key_encrypted, anthropic_key_prefix, monthly_token_quota)
  VALUES ('${tA}', 'enc-A', 'sk-ant…AAAA', 1234)`);
execSync(`${PSQL.replace(/-tAc$/, '')} -q -f data/schema.sql`, { stdio: 'ignore' });

eq(sql(`SELECT lab_id FROM w4h.teams WHERE id = '${tA}'`), tA, 'legacy team became its own lab');
eq(sql(`SELECT name FROM w4h.labs WHERE id = '${tA}'`), 'Legacy A', 'lab keeps the team name');
eq(sql(`SELECT user_id FROM w4h.lab_members WHERE lab_id = '${tA}'`), String(pi), 'team_admin became lab Admin');
eq(sql(`SELECT count(*) FROM w4h.lab_members WHERE lab_id = '${tA}' AND user_id = ${stu}`), '0', 'member is not lab Admin');
eq(sql(`SELECT anthropic_key_prefix || '|' || monthly_token_quota FROM w4h.lab_ai_settings WHERE lab_id = '${tA}'`),
  'sk-ant…AAAA|1234', 'AI key and quota moved to the lab');
execSync(`${PSQL.replace(/-tAc$/, '')} -q -f data/schema.sql`, { stdio: 'ignore' });
eq(sql(`SELECT count(*) FROM w4h.labs WHERE id IN ('${tA}', '${tB}')`), '2', 'schema re-run is idempotent');

// --- Session and lab read.
let s = await login('pi');
const piLab = s.labs.find((l) => l.id === tA);
ok(piLab && piLab.role === 'admin' && piLab.team_ids.includes(tA), 'session lists the lab as Admin');
const stuSession = await login('stu');
eq(stuSession.labs.map((l) => [l.id, l.role]), [[tA, 'member']], 'member sees the lab as member');
let r = await call('GET', `/labs/${tA}`, { token: stuSession.token });
eq([r.status, r.json.admins.length], [200, 0], 'member reads the lab but not its Admins');
r = await call('GET', `/labs/${tA}`, { token: (await login('other')).token });
eq(r.status, 403, 'outsider cannot read the lab');

// --- A second team in the lab copies its Admins.
r = await call('POST', '/teams', { token: s.token, body: { name: `Site 2 ${stamp}` } });
eq(r.status, 201, `create team: ${r.text}`);
const t2 = r.json.id;
eq(r.json.lab_id, tA, 'new team goes in the only lab the caller runs');
eq(adminTeams(pi), '2', 'lab Admin is team_admin on both teams');

// --- Invite Admin to the lab.
r = await call('POST', '/users/add', {
  token: s.token,
  body: { user: { email: emailOf('newadmin'), name: 'New Admin', role: 'team_admin', lab_id: tA } },
});
eq(r.status, 201, `invite Admin to lab: ${r.text}`);
const na = sql(`SELECT id FROM w4h.users WHERE email = '${emailOf('newadmin')}'`);
eq(sql(`SELECT count(*) FROM w4h.lab_members WHERE lab_id = '${tA}' AND user_id = ${na}`), '1', 'invitee is lab Admin');
eq(adminTeams(na), '2', 'invitee is team_admin on every team of the lab');
r = await call('POST', '/users/add', {
  token: (await login('other')).token,
  body: { user: { email: emailOf('sneak'), role: 'team_admin', lab_id: tA } },
});
eq(r.status, 403, 'cannot invite an Admin to someone else\'s lab');

// --- Promote on a team roster = lab Admin; demote removes it everywhere.
r = await call('PATCH', `/teams/${tA}/members/${stu}`, { token: s.token, body: { role: 'team_admin' } });
eq(r.status, 200, `promote: ${r.text}`);
eq(adminTeams(stu), '2', 'promoted on one team = Admin on every team of the lab');
r = await call('PATCH', `/teams/${t2}/members/${stu}`, { token: s.token, body: { role: 'member' } });
eq(r.status, 200, `demote: ${r.text}`);
eq(adminTeams(stu), '0', 'demoted = no team_admin anywhere in the lab');
eq(sql(`SELECT role FROM w4h.team_members WHERE team_id = '${tA}' AND user_id = ${stu}`), 'member', 'still a member');

// --- Lab Admins: add by email, cannot remove self, last Admin protected.
r = await call('POST', `/labs/${tA}/admins`, { token: s.token, body: { email: emailOf('co') } });
eq(r.status, 201, `add Admin: ${r.text}`);
eq(adminTeams(co), '2', 'added Admin covers both teams');
r = await call('DELETE', `/labs/${tA}/admins/${pi}`, { token: s.token });
eq(r.status, 400, 'cannot remove yourself');
r = await call('DELETE', `/labs/${tA}/admins/${co}`, { token: s.token });
eq(r.status, 200, `remove Admin: ${r.text}`);
eq(adminTeams(co), '0', 'removed Admin loses team_admin on every team');
r = await call('DELETE', `/teams/${tA}/members/${na}`, { token: s.token });
eq(r.status, 400, 'cannot drop a lab Admin from one team');

// --- Name, wordmark, logo.
r = await call('PATCH', `/labs/${tA}`, { token: s.token, body: { name: 'Mussina Lab', wordmark: 'MUSSINA' } });
eq([r.status, r.json.name, r.json.wordmark], [200, 'Mussina Lab', 'MUSSINA'], 'rename + wordmark');
r = await call('PATCH', `/labs/${tA}`, { token: s.token, body: { wordmark: 'x'.repeat(25) } });
eq(r.status, 400, 'wordmark length checked');
r = await call('PATCH', `/labs/${tA}`, { token: stuSession.token, body: { name: 'Hijack' } });
eq(r.status, 403, 'member cannot rename');
const png = Buffer.from('89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4890000000d4944415478da63f8ffff3f0005fe02fea7d6a4a80000000049454e44ae426082', 'hex');
r = await call('PUT', `/labs/${tA}/logo`, { token: s.token, body: { data_url: `data:image/png;base64,${png.toString('base64')}` } });
eq([r.status, r.json.has_logo], [200, true], `logo upload: ${r.text}`);
r = await call('PUT', `/labs/${tA}/logo`, { token: s.token, body: { data_url: `data:image/svg+xml;base64,${Buffer.from('<svg/>').toString('base64')}` } });
eq(r.status, 400, 'SVG refused');
r = await call('PUT', `/labs/${tA}/logo`, { token: s.token, body: { data_url: `data:image/png;base64,${Buffer.from('GIF89a-not-a-png').toString('base64')}` } });
eq(r.status, 400, 'content must match the type');
r = await call('PUT', `/labs/${tA}/logo`, { token: s.token, body: { data_url: `data:image/png;base64,${Buffer.concat([png, Buffer.alloc(300 * 1024)]).toString('base64')}` } });
eq(r.status, 400, 'size limit');
const logo = await fetch(`${BASE}/labs/${tA}/logo`, { headers: { authorization: `Bearer ${stuSession.token}` } });
eq([logo.status, logo.headers.get('content-type'), logo.headers.get('x-content-type-options')],
  [200, 'image/png', 'nosniff'], 'member can load the logo, served nosniff');

// --- AI: key per lab, usage sums the lab's teams, quota is the Super admin's.
sql(`INSERT INTO w4h.usage_events (user_id, event_type, metadata) VALUES
  (${pi}, 'ai.chat', '{"team_id":"${tA}","billing_source":"byok","input_tokens":10,"output_tokens":5}'),
  (${pi}, 'ai.chat', '{"team_id":"${t2}","billing_source":"byok","input_tokens":1,"output_tokens":1}')`);
r = await call('GET', `/ai/settings/lab/${tA}`, { token: s.token });
eq(r.status, 200, `lab AI settings: ${r.text}`);
eq(r.json.key_prefix, 'sk-ant…AAAA', 'migrated key shows on the lab');
eq(r.json.usage.team_key_used, 17, 'lab usage sums every team in the lab');
eq(r.json.usage.teams.map((t) => t.tokens).sort(), [15, 2].sort(), 'per-team breakdown');
r = await call('GET', `/ai/settings/team/${t2}`, { token: s.token });
eq(r.json?.usage?.team_key_used ?? r.json?.team_key_used, 17, 'team route resolves to its lab');
r = await call('PATCH', `/ai/settings/lab/${tA}`, { token: s.token, body: { monthly_token_quota: 999999 } });
eq(sql(`SELECT monthly_token_quota FROM w4h.lab_ai_settings WHERE lab_id = '${tA}'`), '1234', 'Admin cannot raise the quota');
r = await call('PATCH', `/ai/settings/lab/${tA}`, { token: s.token, body: { anthropic_api_key: `sk-ant-test-${stamp}` } });
eq([r.status, r.json.has_key], [200, true], `Admin sets the lab key: ${r.text}`);
eq(sql(`SELECT details->>'has_key' FROM w4h.audit_log WHERE action = 'lab.ai_settings.update' AND resource_id = '${tA}' ORDER BY id DESC LIMIT 1`), 'true', 'audited');
r = await call('GET', `/ai/settings/lab/${tA}`, { token: (await login('other')).token });
eq(r.status, 403, 'outsider cannot read lab AI');

// --- New lab, move team.
r = await call('POST', '/labs', { token: s.token, body: { name: `Second Lab ${stamp}` } });
eq(r.status, 201, `new lab: ${r.text}`);
const lab2 = r.json.lab.id;
r = await call('POST', '/teams', { token: s.token, body: { name: 'Ambiguous' } });
eq(r.status, 400, 'with two labs, lab_id is required');
r = await call('POST', `/teams/${t2}/move`, { token: (await login('other')).token, body: { lab_id: lab2 } });
eq(r.status, 403, 'move needs Admin of both labs');
r = await call('POST', `/teams/${t2}/move`, { token: s.token, body: { lab_id: lab2 } });
eq(r.status, 200, `move team: ${r.text}`);
eq(sql(`SELECT lab_id FROM w4h.teams WHERE id = '${t2}'`), lab2, 'team moved');
eq(sql(`SELECT role FROM w4h.team_members WHERE team_id = '${t2}' AND user_id = ${na}`), 'member',
  'old lab\'s other Admin keeps no Admin on the moved team');
r = await call('POST', `/teams/${tA}/move`, { token: s.token, body: { lab_id: lab2 } });
eq(r.status, 400, 'a lab keeps at least one team');
r = await call('GET', `/ai/settings/lab/${tA}`, { token: s.token });
eq(r.json.usage.team_key_used, 15, 'moved team\'s usage leaves the old lab');

console.log(`labs: ${passed} checks passed`);
