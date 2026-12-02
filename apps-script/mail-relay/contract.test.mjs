// The API's relay client (lib/mailer.js) against the real Code.gs, joined by a fetch stub that
// hands each request to doPost the way an Apps Script web app receives it. Sends nothing.
import { test, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { loadRelay } from './gas-mock.mjs';
import { sendMail } from '../../lib/mailer.js';

const KEYS = ['SMTP_HOST', 'SMTP_PORT', 'SMTP_FROM', 'SMTP_REPLY_TO', 'W4H_MAIL_RELAY_URL', 'W4H_MAIL_RELAY_TOKEN'];
const saved = Object.fromEntries(KEYS.map((k) => [k, process.env[k]]));
const realFetch = globalThis.fetch;
const EXEC_URL = 'https://script.google.com/macros/s/AKfycbTEST/exec';

/** A relay with one tester; the API is configured with that tester's token and the /exec URL. */
function setup() {
  const relay = loadRelay();
  relay.ctx.setupSheets();
  const token = relay.ctx.issueToken('Contract test');
  for (const k of KEYS) delete process.env[k];
  Object.assign(process.env, { W4H_MAIL_RELAY_URL: EXEC_URL, W4H_MAIL_RELAY_TOKEN: token });
  const urls = [];
  globalThis.fetch = async (url, init) => {
    urls.push(String(url));
    // Apps Script answers 200 whatever the outcome; the outcome is in the JSON body.
    return new Response(relay.ctx.doPost({ postData: { contents: init.body } }).t, { status: 200 });
  };
  return { ...relay, token, urls };
}

afterEach(() => {
  for (const k of KEYS) {
    if (saved[k] === undefined) delete process.env[k];
    else process.env[k] = saved[k];
  }
  globalThis.fetch = realFetch;
});

test('a send from the API reaches Code.gs at the /exec URL and is delivered', async () => {
  const { sent, urls } = setup();
  const res = await sendMail({ to: 'pi@usc.edu', subject: 'Your sign-in code', text: '123456' });
  assert.equal(res.via, 'relay');
  assert.deepEqual(urls, [EXEC_URL]);
  assert.equal(sent.length, 1);
  assert.equal(sent[0].to, 'pi@usc.edu');
  assert.equal(sent[0].s, 'Your sign-in code');
});

test('an attachment from the API arrives in Code.gs with its name, type and bytes', async () => {
  const { sent } = setup();
  const csv = 'pseudonym,event\nab12,login\n';
  await sendMail({
    to: 'pi@usc.edu', subject: 'usage', text: 'attached',
    attachments: [{ filename: 'w4h-usage.csv', contentType: 'text/csv', content: csv }],
  });
  const [att] = sent[0].o.attachments;
  assert.equal(att.name, 'w4h-usage.csv');
  assert.equal(att.type, 'text/csv');
  assert.equal(Buffer.from(att.bytes).toString('utf8'), csv);
});

test("a refusal from Code.gs (revoked token, recipient not allowed) rejects with code W4H_RELAY and the relay's status", async () => {
  const { ctx, sent, token } = setup();
  await assert.rejects(sendMail({ to: 'someone@gmail.com', subject: 's', text: 't' }), { code: 'W4H_RELAY', status: 403 });
  ctx.revokeToken(token.split('_')[1]);
  await assert.rejects(sendMail({ to: 'pi@usc.edu', subject: 's', text: 't' }), { code: 'W4H_RELAY', status: 401 });
  assert.equal(sent.length, 0);
});

test('a 200 answer that is not the relay\'s JSON (Google\'s "Authorization is required" page) rejects with code W4H_RELAY and status 502', async () => {
  setup();
  globalThis.fetch = async () => new Response('<html><head><title>Authorization is required</title></head><body>…</body></html>', {
    status: 200, headers: { 'content-type': 'text/html' },
  });
  await assert.rejects(sendMail({ to: 'pi@usc.edu', subject: 's', text: 't' }), {
    code: 'W4H_RELAY', status: 502, message: /\("Authorization is required"\).*approve its permissions/,
  });
});

test('the health answer of GET /exec (what a POST turned into a GET reaches) is not a sent message', async () => {
  const { ctx } = setup();
  globalThis.fetch = async () => new Response(ctx.doGet().t, { status: 200 });
  await assert.rejects(sendMail({ to: 'pi@usc.edu', subject: 's', text: 't' }), { code: 'W4H_RELAY', status: 502 });
});
