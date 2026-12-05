// The API's relay client (lib/mailer.js) against the real Code.gs, joined by a fetch stub or by a
// local HTTP server that answers like script.google.com (302, then GET), handing each request to
// doPost the way an Apps Script web app receives it. Sends nothing.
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
  await assert.rejects(sendMail({ to: 'someone@gmail.com', subject: 's', text: 't' }), {
    code: 'W4H_RELAY', status: 403, message: /^W4H mail relay: Recipient gmail\.com is not on the W4H relay.s allowed list$/,
  });
  ctx.revokeToken(token.split('_')[1]);
  await assert.rejects(sendMail({ to: 'pi@usc.edu', subject: 's', text: 't' }), {
    code: 'W4H_RELAY', status: 401, message: /W4H mail relay: Invalid or revoked relay token/,
  });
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

/**
 * A local stand-in for script.google.com: POST …/exec runs doPost and answers 302 to an echo URL,
 * GET on the echo URL returns doPost's JSON, as Apps Script does.
 */
async function appsScriptServer(relay, echoOrigin = '') {
  const http = await import('node:http');
  const outputs = new Map();
  const seen = [];
  const server = http.createServer((req, res) => {
    seen.push(req.method);
    if (req.method === 'GET' && req.url.startsWith('/echo')) {
      res.writeHead(200, { 'content-type': 'application/json' }).end(outputs.get(req.url));
      return;
    }
    let data = '';
    req.on('data', (c) => { data += c; });
    req.on('end', () => {
      const out = relay.ctx.doPost({ postData: { contents: data } }).t;
      const key = `/echo?k=${outputs.size}`;
      outputs.set(key, out);
      res.writeHead(302, { location: echoOrigin + key }).end();
    });
  });
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const url = `http://127.0.0.1:${server.address().port}/macros/s/AKfycbTEST/exec`;
  return { url, seen, close: () => new Promise((r) => server.close(r)) };
}

test('through a real 302 like Apps Script: POST /exec, then GET of the echo URL, one message', async () => {
  const relay = setup();
  globalThis.fetch = realFetch;
  const srv = await appsScriptServer(relay);
  process.env.W4H_MAIL_RELAY_URL = srv.url;
  try {
    assert.deepEqual(await sendMail({ to: 'pi@usc.edu', subject: 's', text: 't' }), { messageId: null, via: 'relay' });
    assert.deepEqual(srv.seen, ['POST', 'GET']);
    assert.equal(relay.sent.length, 1);
  } finally { await srv.close(); }
});

test('a refusal through a real 302 keeps its status and never says the message may still arrive', async () => {
  const relay = setup();
  globalThis.fetch = realFetch;
  const srv = await appsScriptServer(relay);
  process.env.W4H_MAIL_RELAY_URL = srv.url;
  try {
    await assert.rejects(sendMail({ to: 'someone@gmail.com', subject: 's', text: 't' }), {
      code: 'W4H_RELAY', status: 403, message: /^W4H mail relay: Recipient gmail\.com is not on the W4H relay.s allowed list$/,
    });
    assert.deepEqual(srv.seen, ['POST', 'GET']);
  } finally { await srv.close(); }
});

test('a refused connection after the 302 (the script has run) says the message may still arrive', async () => {
  const http = await import('node:http');
  const relay = setup();
  globalThis.fetch = realFetch;
  const dead = http.createServer(); await new Promise((r) => dead.listen(0, '127.0.0.1', r));
  const deadOrigin = `http://127.0.0.1:${dead.address().port}`; await new Promise((r) => dead.close(r));
  const srv = await appsScriptServer(relay, deadOrigin);
  process.env.W4H_MAIL_RELAY_URL = srv.url;
  try {
    await assert.rejects(sendMail({ to: 'pi@usc.edu', subject: 's', text: 't' }), { code: 'W4H_RELAY', mayHaveSent: true, message: /ECONNREFUSED.*may still arrive/ });
    assert.equal(relay.sent.length, 1);
  } finally { await srv.close(); }
});

test('a busy relay is one request, rejects 503, and the Log reads busy', async () => {
  const relay = setup();
  relay.state.lockBusy = true;
  await assert.rejects(sendMail({ to: 'pi@usc.edu', subject: 's', text: 't' }), { code: 'W4H_RELAY', status: 503, message: /busy/ });
  assert.equal(relay.urls.length, 1);
  assert.equal(relay.sent.length, 0);
  assert.deepEqual(relay.sheets.Log.rows.slice(1).map((r) => r[2]), ['busy']);
});

test('a relay Sheet without a Log tab still sends, and the caller just gets sent', async (t) => {
  t.mock.method(console, 'warn', () => {});
  const relay = setup();
  delete relay.sheets.Log;
  assert.deepEqual(await sendMail({ to: 'pi@usc.edu', subject: 's', text: 't' }), { messageId: null, via: 'relay' });
  assert.equal(relay.sent.length, 1);
});

test('html, reply_to and a binary (gzip) attachment reach MailApp unchanged', async () => {
  const { gzipSync } = await import('node:zlib');
  const { sent } = setup();
  process.env.SMTP_REPLY_TO = 'owner@usc.edu';
  const gz = gzipSync(Buffer.from('pseudonym,event\nab12,login\n'));
  await sendMail({
    to: 'pi@usc.edu', subject: 'usage', text: 't', html: '<b>x</b>',
    attachments: [{ filename: 'w4h-usage.csv.gz', contentType: 'application/gzip', content: gz }],
  });
  assert.equal(sent[0].o.htmlBody, '<b>x</b>');
  assert.equal(sent[0].o.replyTo, 'owner@usc.edu');
  assert.ok(Buffer.from(sent[0].o.attachments[0].bytes).equals(gz));
});
