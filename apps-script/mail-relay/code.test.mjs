// node apps-script/mail-relay/code.test.mjs — runs Code.gs against mocked Google services (sends nothing).
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { createHash } from 'node:crypto';
import { loadRelay } from './gas-mock.mjs';

const { ctx, sheets, sent, props, state, errors, logs, post } = loadRelay();
// the last Executions line of a level, parsed: `W4H relay: {...}`
const exec = (lines) => JSON.parse(lines.at(-1).replace(/^W4H relay: /, ''));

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
// Executions: one line per request with who and what (the Log row's fields), never subjects or addresses
const idA = tokA.split('_')[1];
ok(JSON.stringify(exec(logs)) === JSON.stringify({ tester_id: idA, outcome: 'sent', recipients: 1, domains: 'usc.edu', attachments: 0 }) && !logs.at(-1).includes('pi@usc.edu') && !logs.at(-1).includes('sign-in'), 'a clean send: one Executions info line, metadata only');
ok(post({ ...base }).status === 401 && exec(errors).tester_id === '' && exec(errors).outcome === 'unauthorized', 'missing token');
const nLogs = logs.length;
ok(post({ ...base, token: tokA.slice(0, -1) + 'x' }).status === 401, 'wrong secret');
ok(JSON.stringify(exec(errors)) === JSON.stringify({ tester_id: idA, outcome: 'unauthorized', recipients: 0, domains: '', attachments: 0, status: 401, error: 'Invalid or revoked relay token' }) && sheets.Log.rows.at(-1)[1] === idA && logs.length === nLogs, 'refused token: Executions error line and Log row name the tester id the token names, never its secret');
ok(post({ ...base, token: tokA, to: 'x@ucla.edu' }).status === 403, 'other domain blocked');
ok(exec(errors).tester_id === idA && exec(errors).status === 403 && /ucla\.edu/.test(exec(errors).error), 'refusal: Executions error line names the tester and the reason');
ok(post({ ...base, token: tokA, to: 'x@usc.edu.evil.com' }).status === 403, 'look-alike domain blocked');
ok(post({ ...base, token: tokA, to: 'lab@med.usc.edu' }).ok, 'subdomain allowed');
// per-tester extra + global address
const rowA = sheets.Testers.rows.find((r) => tokA.includes(r[0])); rowA[5] = 'collab@ucla.edu, @stanford.edu';
ok(post({ ...base, token: tokA, to: 'collab@ucla.edu' }).ok, 'per-tester extra address');
ok(post({ ...base, token: tokA, to: 'other@ucla.edu' }).status === 403, 'an address entry allows that address only, not its domain');
ok(post({ ...base, token: tokA, to: 'prof@stanford.edu' }).ok, 'per-tester extra domain');
ok(post({ ...base, token: tokB, to: 'collab@ucla.edu' }).status === 403, 'extras do not leak to other testers');
sheets.Allowed.appendRow(['team@w4h.example', 'usage logs']);
ok(post({ ...base, token: tokB, to: 'team@w4h.example' }).ok, 'global single address');
ok(post({ ...base, token: tokB, subject: 'a\r\nBcc: x@y.z' }).status === 400, 'header injection');
ok(post({ ...base, token: tokB, attachments: [{ filename: '../x', content_base64: '' }] }).status === 400, 'bad filename');
const att = post({ ...base, token: tokB, reply_to: 'owner@usc.edu', attachments: [{ filename: 'w4h-usage.csv', content_type: 'text/csv; charset=utf-8', content_base64: Buffer.from('a,b\n').toString('base64') }] });
ok(att.ok && sent.at(-1).o.attachments[0].name === 'w4h-usage.csv' && sent.at(-1).o.attachments[0].type === 'text/csv' && sent.at(-1).o.replyTo === 'owner@usc.edu', 'attachment and reply-to');
// daily limit per tester
const rowB = sheets.Testers.rows.find((r) => tokB.includes(r[0])); rowB[3] = 4;
const today = new Date().toISOString().slice(0, 10);
const key = (row) => `usage:${today}:${row[0]}`; // live key format
ok(Number(props.get(key(rowB))) === 2, 'usage counted per tester per UTC day');
const usedB = Number(props.get(key(rowB)));
for (let i = usedB; i < 4; i++) post({ ...base, token: tokB });
ok(post({ ...base, token: tokB }).status === 429, 'per-tester daily limit');
ok(post({ ...base, token: tokA }).ok, 'other tester unaffected');
// Log row of a send: counts and distinct domains, never addresses
const countA = Number(props.get(key(rowA)));
post({ ...base, token: tokA, to: ['a@usc.edu', 'b@med.usc.edu', 'c@usc.edu'], attachments: [{ filename: 'a.txt', content_base64: '' }] });
ok(Number(props.get(key(rowA))) === countA + 3, 'the daily count adds one per recipient');
ok(JSON.stringify(sheets.Log.rows.at(-1).slice(1)) === JSON.stringify([rowA[0], 'sent', 3, 'usc.edu med.usc.edu', 1]), 'sent row: tester, outcome, recipient count, domains, attachment count');
// failures: one Log row with the matching outcome; a problem after the send never turns the answer into an error
const logged = () => sheets.Log.rows.at(-1)[2];
// busy
state.lockBusy = true; let r = post({ ...base, token: tokA }); state.lockBusy = false;
ok(r.status === 503 && /busy/.test(r.error) && logged() === 'busy', 'busy: 503, clear message, logged');
// count write fails after send: ok + warning, never an error
state.propsThrow = true; r = post({ ...base, token: tokA }); state.propsThrow = false;
ok(r.ok === true && /daily count/.test(r.warning) && logged() === 'sent', 'count failure: sent + warning');
// Log write fails / Log tab missing: ok + warning naming it; refusals keep status + warning
sheets.Log.failWrites = true; r = post({ ...base, token: tokA });
ok(r.ok && /could not write its Log row \(Sheets write failed\)/.test(r.warning), 'Log write failure reaches the answer');
r = post({ ...base, token: tokA, to: 'x@ucla.edu' }); ok(r.status === 403 && /Log row/.test(r.warning), 'refusal keeps 403 + warning');
sheets.Log.failWrites = false;
const tab = sheets.Log; delete sheets.Log; r = post({ ...base, token: tokA }); sheets.Log = tab;
ok(r.ok && r.warning === 'the relay Sheet has no Log tab', 'no Log tab: sent + warning');
ok(exec(errors).outcome === 'sent' && exec(errors).tester_id === idA && exec(errors).warning === 'the relay Sheet has no Log tab', 'no Log tab: Executions still has the row, at error level, with the warning');
state.propsThrow = true; sheets.Log.failWrites = true; r = post({ ...base, token: tokA }); state.propsThrow = false; sheets.Log.failWrites = false;
ok(r.ok && r.warning === 'the relay could not add this message to the daily count (Properties write failed); the relay could not write its Log row (Sheets write failed)', 'count and Log both fail: sent, both warnings joined');
state.releaseThrows = true; r = post({ ...base, token: tokA }); state.releaseThrows = false;
ok(r.ok === true && logged() === 'sent' && errors.at(-1) === 'W4H relay: could not release the script lock (Lock release failed)', 'a lock release that throws after a send still answers sent, and Executions says so');
// quotas, send error, internal error, bad JSON
state.quota = 0; r = post({ ...base, token: tokA }); state.quota = 50;
ok(r.status === 429 && /Gmail quota/.test(r.error) && logged() === 'gmail_quota', 'gmail_quota');
state.sendThrows = true; r = post({ ...base, token: tokA }); state.sendThrows = false;
ok(r.status === 502 && /Gmail refused: test/.test(r.error) && logged() === 'send_error', 'send_error names Gmail reason');
const n0 = sent.length; state.propsReadThrow = true; r = post({ ...base, token: tokA }); state.propsReadThrow = false;
ok(r.status === 500 && /internal error: Properties read failed/.test(r.error) && logged() === 'error' && sent.length === n0, '500 carries message, Log row error, nothing sent');
for (const name of ['Testers', 'Allowed']) {
  const n1 = sent.length; const t = sheets[name]; delete sheets[name]; r = post({ ...base, token: tokA }); sheets[name] = t;
  ok(r.status === 500 && r.error === `The relay hit an internal error: the relay Sheet has no ${name} tab` && logged() === 'error' && sent.length === n1, `no ${name} tab: 500 naming it, error row, nothing sent`);
  ok(exec(errors).outcome === 'error' && exec(errors).tester_id === idA && exec(errors).status === 500, `no ${name} tab: Executions names whose request it was`);
}
ok(post('{nope').status === 400 && logged() === 'rejected_400', 'bad JSON leaves a row');
ok(post({ ...base, token: tokA, attachments: [{ filename: 'a.csv', content_base64: 'not base64!' }] }).status === 400, 'bad base64: 400');
ok(post({ ...base, token: tokA, attachments: Array.from({ length: 6 }, (_, i) => ({ filename: `f${i}.txt`, content_base64: '' })) }).status === 400, '6 attachments: 400');
ok(sheets.Log.rows.every((v) => v.length === 6), 'every Log row has 6 columns');
ok(ctx.revokeToken(rowA[0]) && post({ ...base, token: tokA }).status === 401, 'revoke works immediately');
const logText = JSON.stringify(sheets.Log.rows);
ok(!logText.includes('654321') && !logText.includes('sign-in') && !logText.includes('pi@usc.edu'), 'log has metadata only');
// Set up sheets: the Log header has 6 columns, and an existing header is never rewritten
{
  const s = loadRelay();
  s.ctx.setupSheets(); s.ctx.setupSheets();
  ok(JSON.stringify(s.sheets.Log.rows) === JSON.stringify([['time', 'tester_id', 'outcome', 'recipients', 'domains', 'attachments']]), 'Log header, written once');
  s.sheets.Log.rows[0][0] = 'when'; s.ctx.setupSheets();
  ok(s.sheets.Log.rows[0][0] === 'when', 'an existing Log header is left alone');
}
// every refusal answers its reason and leaves one Log row with its outcome; nothing is sent
{
  const s = loadRelay();
  s.ctx.setupSheets();
  const tok = s.ctx.issueToken('T');
  s.sheets.Testers.rows.at(-1)[3] = 1; // daily limit 1, so two recipients are over it
  const files = (bytes) => [{ filename: 'big.bin', content_base64: Buffer.alloc(bytes).toString('base64') }];
  const cases = [
    [{ ...base }, 401, 'unauthorized', /Invalid or revoked relay token/],
    [{ ...base, token: tok, to: 'x@ucla.edu' }, 403, 'rejected_403', /ucla\.edu.*allowed list/],
    [{ ...base, token: tok, to: 'x@evilusc.edu' }, 403, 'rejected_403', /evilusc\.edu.*allowed list/],
    [{ ...base, token: tok, to: 'evil@gmail.com,x.usc.edu' }, 400, 'rejected_400', /^Invalid recipient address$/],
    [{ ...base, token: tok, subject: '' }, 400, 'rejected_400', /subject is required/],
    [{ ...base, token: tok, attachments: files(8 * 1024 * 1024 + 1) }, 413, 'rejected_413', /too large/],
    [{ ...base, token: tok, to: ['a@usc.edu', 'b@usc.edu'] }, 429, 'rate_limited', /Daily email limit reached/],
  ];
  for (const [body, status, outcome, re] of cases) {
    const rows = s.sheets.Log.rows.length; const res = s.post(body); const row = s.sheets.Log.rows.at(-1);
    const line = JSON.parse(s.errors.at(-1).replace(/^W4H relay: /, ''));
    ok(res.ok === false && res.status === status && re.test(res.error) && s.sheets.Log.rows.length === rows + 1 && row[2] === outcome && row.length === 6 && s.sent.length === 0, `${outcome} (${status}): reason and one Log row`);
    ok(line.outcome === outcome && line.status === status && line.error === res.error, `${outcome} (${status}): one Executions error line with the reason`);
  }
  ok(s.post({ ...base, token: tok, attachments: files(8 * 1024 * 1024) }).ok === true, 'exactly 8 MiB of attachments is accepted');
}
// a Testers row written by the live relay still authenticates, and issueToken stores the same hash
{
  const s = loadRelay();
  s.ctx.setupSheets();
  let secret; let digest;
  for (let i = 0; ; i++) { // a digest with a byte below 0x10 (zero-padded) and one above 0x7f (signed in Apps Script)
    secret = `live${i}`.padEnd(40, 'x');
    digest = createHash('sha256').update(secret).digest();
    if (digest.some((b) => b < 0x10) && digest.some((b) => b > 0x7f)) break;
  }
  s.sheets.Testers.appendRow(['abcdef12', 'Live', digest.toString('hex'), 30, true, '', '', '']);
  ok(s.post({ ...base, token: 'w4hmr_abcdef12_' + secret }).ok === true, 'a Testers row written by the live relay still authenticates');
  const issued = s.ctx.issueToken('New');
  ok(s.sheets.Testers.rows.at(-1)[2] === createHash('sha256').update(issued.split('_')[2]).digest('hex'), 'issueToken stores the sha256 hex of the secret');
}
const manifest = JSON.parse(fs.readFileSync(new URL('./appsscript.json', import.meta.url), 'utf8'));
ok(manifest.webapp.executeAs === 'USER_DEPLOYING' && manifest.webapp.access === 'ANYONE_ANONYMOUS', 'manifest keeps the web app open to the kits and running as the owner');
const health = JSON.parse(ctx.doGet().t);
ok(health.ok, 'health');
ok(/^\d{4}-\d{2}-\d{2}\.\d+$/.test(health.version) && health.version === ctx.RELAY_VERSION, 'health names the deployed RELAY_VERSION');
console.log(`PASS ${n} checks`);
