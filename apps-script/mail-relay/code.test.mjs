// node apps-script/mail-relay/code.test.mjs — runs Code.gs against mocked Google services (sends nothing).
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { loadRelay } from './gas-mock.mjs';

const { ctx, sheets, sent, props, state, errors, post } = loadRelay();

let n = 0; const ok = (c, m) => { assert.ok(c, m); n++; };
ctx.setupSheets();
state.uuids.push('01234567-0123-4123-8123-012345678901'); // all digits: Sheets would store 01234567 as a number
ok(sheets.Allowed.rows[1][0] === 'usc.edu', 'usc.edu allowed by default');
const tokA = ctx.issueToken('Tester A');
const tokB = ctx.issueToken('Tester B');
ok(/^w4hmr_[a-f0-9]{8}_[a-f0-9]{48}$/.test(tokA), 'token format matches the API and container relay');
ok(!JSON.stringify(sheets.Testers.rows).includes(tokA.split('_')[2]), 'sheet stores hash only');
ok(/[a-df]/.test(tokA.split('_')[1]), 'tester id keeps a letter, so Sheets stores it as text');
const base = { to: 'pi@usc.edu', subject: 'Your W4H sign-in code', text: 'Code 654321' };
ok(post({ ...base, token: tokA }).ok === true, 'sends with a valid token');
ok(sent[0].o.name === 'W4H Pilot' && sent[0].to === 'pi@usc.edu', 'sends as W4H Pilot');
ok(post({ ...base }).status === 401, 'missing token');
ok(post({ ...base, token: tokA.slice(0, -1) + 'x' }).status === 401, 'wrong secret');
ok(post({ ...base, token: tokA, to: 'x@ucla.edu' }).status === 403, 'other domain blocked');
ok(post({ ...base, token: tokA, to: 'x@usc.edu.evil.com' }).status === 403, 'look-alike domain blocked');
ok(post({ ...base, token: tokA, to: 'lab@med.usc.edu' }).ok, 'subdomain allowed');
// per-tester extra + global address
const rowA = sheets.Testers.rows.find((r) => tokA.includes(r[0])); rowA[5] = 'collab@ucla.edu, @stanford.edu';
ok(post({ ...base, token: tokA, to: 'collab@ucla.edu' }).ok, 'per-tester extra address');
ok(post({ ...base, token: tokA, to: 'prof@stanford.edu' }).ok, 'per-tester extra domain');
ok(post({ ...base, token: tokB, to: 'collab@ucla.edu' }).status === 403, 'extras do not leak to other testers');
sheets.Allowed.appendRow(['team@w4h.example', 'usage logs']);
ok(post({ ...base, token: tokB, to: 'team@w4h.example' }).ok, 'global single address');
ok(post({ ...base, token: tokB, subject: 'a\r\nBcc: x@y.z' }).status === 400, 'header injection');
ok(post({ ...base, token: tokB, attachments: [{ filename: '../x', content_base64: '' }] }).status === 400, 'bad filename');
const att = post({ ...base, token: tokB, reply_to: 'owner@usc.edu', attachments: [{ filename: 'w4h-usage.csv', content_type: 'text/csv; charset=utf-8', content_base64: Buffer.from('a,b\n').toString('base64') }] });
ok(att.ok && sent.at(-1).o.attachments[0].name === 'w4h-usage.csv' && sent.at(-1).o.attachments[0].type === 'text/csv' && sent.at(-1).o.replyTo === 'owner@usc.edu', 'attachment and reply-to');
ok(post('{nope').status === 400, 'bad JSON');
// daily limit per tester
const rowB = sheets.Testers.rows.find((r) => tokB.includes(r[0])); rowB[3] = 4;
const today = new Date().toISOString().slice(0, 10);
const usedB = Number(props.get('usage:' + rowB[0]).split(':')[1]);
ok(props.get('usage:' + rowB[0]) === `${today}:${usedB}`, 'one usage key per tester: <UTC day>:<recipients>');
for (let i = usedB; i < 4; i++) post({ ...base, token: tokB });
ok(post({ ...base, token: tokB }).status === 429, 'per-tester daily limit');
ok(post({ ...base, token: tokA }).ok, 'other tester unaffected');
props.set('usage:' + rowB[0], '2000-01-01:4');
ok(post({ ...base, token: tokB }).ok && props.get('usage:' + rowB[0]) === `${today}:1`, 'a new UTC day starts the count again');
// failures: one Log row with the matching outcome, and nothing that was sent is ever answered as an error
const logged = () => sheets.Log.rows.at(-1)[2];
const sentBefore = sent.length;
state.lockBusy = true; ok(post({ ...base, token: tokA }).status === 503 && logged() === 'busy', 'busy lock: 503, logged'); state.lockBusy = false;
ok(sent.length === sentBefore, 'nothing sent while busy');
state.propsThrow = true;
ok(post({ ...base, token: tokA }).ok === true && sent.length === sentBefore + 1 && logged() === 'sent_unrecorded', 'sent, usage not recorded: answer stays ok, Log says sent_unrecorded');
state.propsThrow = false;
sheets.Log.failWrites = true;
ok(post({ ...base, token: tokA }).ok === true, 'sent, Log not written: answer stays ok');
ok(post({ ...base }).status === 401 && post({ ...base, token: tokA, to: 'x@ucla.edu' }).status === 403, 'Log not written: refusals keep their status');
sheets.Log.failWrites = false;
ok(errors.some((e) => /could not record usage/.test(e)) && errors.some((e) => /could not write the Log row .*"sent"/.test(e)), 'bookkeeping failures go to Executions');
state.quota = 0; ok(post({ ...base, token: tokA }).status === 429, 'Gmail quota respected'); state.quota = 50;
state.sendThrows = true; ok(post({ ...base, token: tokA }).status === 502 && sheets.Log.rows.at(-1)[2] === 'send_error', 'send failure'); state.sendThrows = false;
ok(ctx.revokeToken(rowA[0]) && post({ ...base, token: tokA }).status === 401, 'revoke works immediately');
const logText = JSON.stringify(sheets.Log.rows);
ok(!logText.includes('654321') && !logText.includes('sign-in') && !logText.includes('pi@usc.edu'), 'log has metadata only');
// Log columns, request ids, refusals and 500s, on a fresh relay
{
  const r = loadRelay();
  const L = r.sheets;
  r.ctx.setupSheets();
  L.Log.rows[0] = ['time', 'tester_id', 'outcome', 'recipients', 'domains', 'attachments']; // every version before 2026-12-02.2, incl. the live Log
  r.ctx.setupSheets();
  ok(JSON.stringify(L.Log.rows[0]) === JSON.stringify([...r.ctx.LOG_HEADERS]) && L.Log.rows[0].length === 8, 'Set up sheets relabels an older Log header');
  const tok = r.ctx.issueToken('T'); const tok2 = r.ctx.issueToken('U');
  const id = tok.split('_')[1];
  const row = () => { const v = L.Log.rows.at(-1); return { outcome: v[2], recipients: v[3], domains: v[4], attachments: v[5], rid: v[6], used: v[7] }; };
  const m = { token: tok, to: 'pi@usc.edu', subject: 's', text: 't' };
  const rid = (n) => `req-${String(n).padStart(8, '0')}`;

  ok(r.post({ ...m, request_id: rid(1), to: ['a@usc.edu', 'b@ucla.edu'] }).status === 403, 'not allowed: 403');
  let x = row(); ok(x.outcome === 'rejected_403' && x.recipients === 2 && x.domains === 'usc.edu ucla.edu' && x.rid === rid(1) && x.used === 0, 'rejected_403 row names the domains asked for');
  ok(r.post({ ...m, to: ['a@usc.edu', 'b@=HYPERLINK("x")'] }).status === 400 && row().domains === 'usc.edu', 'only well-formed domains reach the Log (no formulas)');
  ok(r.post({ ...m, attachments: [{ filename: 'a.csv', content_base64: 'not base64!' }] }).status === 400, 'bad base64: 400, not 500');
  x = row(); ok(x.outcome === 'rejected_400' && x.attachments === 1, 'rejected_400 row counts the attachments asked for');
  const six = Array.from({ length: 6 }, (_, i) => ({ filename: `f${i}.txt`, content_base64: '' }));
  ok(r.post({ ...m, attachments: six }).status === 400 && r.sent.length === 0, 'more than 5 attachments: 400, nothing sent');
  ok(r.post({ ...m, to: 'nope' }).status === 400 && row().domains === '', 'invalid address: no domain logged');

  ok(r.post({ ...m, request_id: rid(2) }).ok && row().outcome === 'sent' && row().rid === rid(2) && row().used === 1, 'sent row: request id, used_today 1');
  const again = r.post({ ...m, request_id: rid(2) });
  ok(again.ok && again.duplicate === true && 'message_id' in again && r.sent.length === 1, 'repeated request_id: ok, duplicate, not sent again');
  ok(row().outcome === 'duplicate' && row().used === 1 && r.props.get('usage:' + id).endsWith(':1'), 'duplicate: logged, not counted');
  ok(r.post({ ...m, token: tok2, request_id: rid(2) }).ok && r.sent.length === 2, 'request ids are per tester');
  ok(r.post({ ...m }).ok && row().rid === '' && row().used === 2, 'no request_id: sent and counted');

  L.Testers.rows.find((v) => v[0] === id)[3] = 3;
  ok(r.post({ ...m, request_id: rid(3) }).ok && row().used === 3, 'third recipient of 3');
  ok(r.post({ ...m, request_id: rid(3) }).duplicate === true, 'retry of the day\'s last allowed message: duplicate, not 429');
  L.Allowed.rows.splice(1, 1); // usc.edu removed between an attempt and its retry
  ok(r.post({ ...m, request_id: rid(3) }).duplicate === true, 'retry after the Sheet changed: still duplicate, not 403');
  L.Allowed.rows.splice(1, 0, ['usc.edu', '']);
  ok(r.post({ ...m, request_id: rid(4) }).status === 429 && row().outcome === 'rate_limited' && row().used === 3, 'over the tester limit: 429 rate_limited, used_today logged');
  L.Testers.rows.find((v) => v[0] === id)[3] = 50;
  for (let i = 5; i < 30; i++) r.post({ ...m, request_id: rid(i) });
  ok(r.props.get('sent:' + id).split(' ').length === 20 && r.props.get('sent:' + id).startsWith(rid(29)), 'sent ids: last 20 kept, newest first');

  r.state.quota = 0;
  const q = r.post({ ...m, request_id: rid(40) });
  ok(q.status === 429 && /Gmail quota/.test(q.error) && row().outcome === 'gmail_quota', 'Gmail quota: 429 gmail_quota, message says Gmail');
  r.state.quota = 100;

  const rows = L.Log.rows.length; const sentN = r.sent.length;
  r.state.propsReadThrow = true;
  const e500 = r.post({ ...m, request_id: rid(41) });
  r.state.propsReadThrow = false;
  ok(e500.ok === false && e500.status === 500 && /try again/.test(e500.error) && L.Log.rows.length === rows && r.sent.length === sentN, '500: JSON answer, nothing sent, no Log row');
  ok(r.post({ ...m, request_id: rid(41) }).ok && r.sent.length === sentN + 1, 'the retry after a 500 sends');
  const n0 = r.sent.length;
  ok(r.post({ ...m }).ok && !r.post({ ...m }).duplicate && r.sent.length === n0 + 2, 'no request_id: a repeat is sent again, never a duplicate');
  for (const bad of ['=HYPERLINK("x")', 'a b c d e f g h']) {
    const before = r.props.get('sent:' + id);
    ok(r.post({ ...m, request_id: bad }).ok && row().rid === '' && r.props.get('sent:' + id) === before, `request_id ${JSON.stringify(bad)}: ignored, not logged, not kept`);
  }
  r.state.sendThrows = true;
  ok(r.post({ ...m, request_id: rid(90) }).status === 502 && row().outcome === 'send_error', 'send_error: 502');
  r.state.sendThrows = false;
  const sentNow = r.sent.length;
  const again90 = r.post({ ...m, request_id: rid(90) });
  ok(again90.ok && !again90.duplicate && r.sent.length === sentNow + 1, 'retry after a send_error sends: only a send records the id');
  r.state.onLock = () => { const inner = r.post({ ...m, request_id: rid(91) }); ok(inner.ok && !inner.duplicate, 'first of two concurrent attempts sends'); };
  const second = r.post({ ...m, request_id: rid(91) });
  ok(second.duplicate === true && r.sent.length === sentNow + 2, 'an attempt that waited for the lock sees the other one\'s send: duplicate, one mail');
  const logTab = L.Log; delete L.Log; // the Log tab renamed or deleted
  r.post({ ...m, request_id: rid(92) });
  ok(r.errors.some((e) => e.includes('no Log tab') && e.includes(rid(92)) && e.includes('"sent"')), 'no Log tab: the full row goes to Executions');
  L.Log = logTab;
  ok(L.Log.rows.slice(1).every((v) => v.length === 8), 'every Log row has the 8 columns');
  L.Log.failWrites = true; r.post({ ...m, request_id: rid(42) }); L.Log.failWrites = false;
  ok(r.errors.some((e) => e.includes('"sent"') && e.includes(rid(42))), 'a Log row that cannot be written goes to Executions in full');
}
const manifest = JSON.parse(fs.readFileSync(new URL('./appsscript.json', import.meta.url), 'utf8'));
ok(manifest.webapp.executeAs === 'USER_DEPLOYING' && manifest.webapp.access === 'ANYONE_ANONYMOUS', 'manifest keeps the web app open to the kits and running as the owner');
const health = JSON.parse(ctx.doGet().t);
ok(health.ok, 'health');
ok(/^\d{4}-\d{2}-\d{2}\.\d+$/.test(health.version) && health.version === ctx.RELAY_VERSION, 'health names the deployed RELAY_VERSION');
console.log(`PASS ${n} checks`);
