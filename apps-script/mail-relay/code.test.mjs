// node apps-script/mail-relay/code.test.mjs — runs Code.gs against mocked Google services (sends nothing).
import assert from 'node:assert/strict';
import { loadRelay } from './gas-mock.mjs';

const { ctx, sheets, sent, props, state, post } = loadRelay();

let n = 0; const ok = (c, m) => { assert.ok(c, m); n++; };
ctx.setupSheets();
ok(sheets.Allowed.rows[1][0] === 'usc.edu', 'usc.edu allowed by default');
const tokA = ctx.issueToken('Tester A');
const tokB = ctx.issueToken('Tester B');
ok(/^w4hmr_[a-f0-9]{8}_[a-f0-9]{48}$/.test(tokA), 'token format matches the API and container relay');
ok(!JSON.stringify(sheets.Testers.rows).includes(tokA.split('_')[2]), 'sheet stores hash only');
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
const usedB = Number([...props.entries()].find(([k]) => k.endsWith(rowB[0]))[1]);
for (let i = usedB; i < 4; i++) post({ ...base, token: tokB });
ok(post({ ...base, token: tokB }).status === 429, 'per-tester daily limit');
ok(post({ ...base, token: tokA }).ok, 'other tester unaffected');
state.quota = 0; ok(post({ ...base, token: tokA }).status === 429, 'Gmail quota respected'); state.quota = 50;
state.sendThrows = true; ok(post({ ...base, token: tokA }).status === 502, 'send failure'); state.sendThrows = false;
ok(ctx.revokeToken(rowA[0]) && post({ ...base, token: tokA }).status === 401, 'revoke works immediately');
const logText = JSON.stringify(sheets.Log.rows);
ok(!logText.includes('654321') && !logText.includes('sign-in') && !logText.includes('pi@usc.edu'), 'log has metadata only');
const health = JSON.parse(ctx.doGet().t);
ok(health.ok, 'health');
ok(/^\d{4}-\d{2}-\d{2}\.\d+$/.test(health.version) && health.version === ctx.RELAY_VERSION, 'health names the deployed RELAY_VERSION');
console.log(`PASS ${n} checks`);
