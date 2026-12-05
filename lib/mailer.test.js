import { test, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { mailVia, relayEndpoint, sendMail } from './mailer.js';

const KEYS = ['SMTP_HOST', 'SMTP_PORT', 'SMTP_FROM', 'SMTP_REPLY_TO', 'W4H_MAIL_RELAY_URL', 'W4H_MAIL_RELAY_TOKEN'];
const saved = Object.fromEntries(KEYS.map((k) => [k, process.env[k]]));
const realFetch = globalThis.fetch;

const APPS_SCRIPT = 'https://script.google.com/macros/s/ABC/exec';
const RELAY_ENV = { W4H_MAIL_RELAY_URL: APPS_SCRIPT, W4H_MAIL_RELAY_TOKEN: 'w4hmr_x_y' };
// Port 1 on loopback refuses at once, so an SMTP attempt fails fast without sending anything.
const DEAD_SMTP = { SMTP_HOST: '127.0.0.1', SMTP_PORT: '1', SMTP_FROM: 'w4h@example.org' };
const msg = { to: 'a@usc.edu', subject: 's', text: 't' };

function setEnv(values) {
  for (const k of KEYS) delete process.env[k];
  Object.assign(process.env, values);
}

/** Replaces fetch with a stub answering `reply`; returns the list of requests it saw. */
function stubFetch(reply = { ok: true, message_id: null }, status = 200) {
  const seen = [];
  globalThis.fetch = async (url, init) => {
    seen.push({ url: String(url), body: JSON.parse(init.body) });
    return new Response(JSON.stringify(reply), { status });
  };
  return seen;
}

afterEach(() => {
  for (const k of KEYS) {
    if (saved[k] === undefined) delete process.env[k];
    else process.env[k] = saved[k];
  }
  globalThis.fetch = realFetch;
});

test('Apps Script URLs (…/exec) are posted to unchanged apart from a trailing slash', () => {
  const urls = [
    APPS_SCRIPT,
    'https://script.google.com/a/macros/usc.edu/s/ABC/exec',
    `${APPS_SCRIPT}?path=`,
  ];
  for (const url of urls) assert.equal(relayEndpoint(url), url);
  assert.equal(relayEndpoint(`${APPS_SCRIPT}/`), APPS_SCRIPT);
});

test('container relay URLs get /v1/send, once', () => {
  assert.equal(relayEndpoint('https://relay.example.org'), 'https://relay.example.org/v1/send');
  assert.equal(relayEndpoint('http://127.0.0.1:8080/'), 'http://127.0.0.1:8080/v1/send');
  assert.equal(relayEndpoint('https://relay.example.org/w4h'), 'https://relay.example.org/w4h/v1/send');
  assert.equal(relayEndpoint('https://relay.example.org/?x=1'), 'https://relay.example.org/v1/send?x=1');
  assert.equal(relayEndpoint('https://relay.example.org/v1/send'), 'https://relay.example.org/v1/send');
  assert.equal(relayEndpoint('https://relay.example.org/myexec'), 'https://relay.example.org/myexec/v1/send');
});

test('a relay URL that is not http(s) throws an error naming the setting', () => {
  for (const bad of ['script.google.com/macros/s/ABC/exec', 'relay:8080', 'relay.example.org:443', 'ftp://relay/']) {
    assert.throws(() => relayEndpoint(bad), { code: 'W4H_RELAY', message: /W4H_MAIL_RELAY_URL is not a valid URL/ }, bad);
  }
});

test('mailVia: saved SMTP wins over the relay; relay used only without SMTP', () => {
  setEnv(RELAY_ENV);
  assert.equal(mailVia(), 'relay');
  setEnv({ ...DEAD_SMTP, ...RELAY_ENV });
  assert.equal(mailVia(), 'smtp');
});

test('sendMail posts to the endpoint matching the relay type, token in the body', async () => {
  const seen = stubFetch();
  setEnv(RELAY_ENV);
  assert.deepEqual(await sendMail(msg), { messageId: null, via: 'relay' });
  setEnv({ W4H_MAIL_RELAY_URL: 'https://relay.example.org/', W4H_MAIL_RELAY_TOKEN: 'w4hmr_x_y' });
  await sendMail(msg);

  assert.deepEqual(seen.map((s) => s.url), [APPS_SCRIPT, 'https://relay.example.org/v1/send']);
  assert.equal(seen[0].body.token, 'w4hmr_x_y'); // Apps Script reads the token from the body
});

test('sendMail uses SMTP, never the relay, when SMTP is saved or passed explicitly', async () => {
  const seen = stubFetch();
  setEnv({ ...DEAD_SMTP, ...RELAY_ENV });
  await assert.rejects(sendMail(msg), { code: 'ESOCKET', message: /ECONNREFUSED 127\.0\.0\.1:1/ }); // SMTP attempted (and refused), relay untouched
  setEnv(RELAY_ENV);
  await assert.rejects(sendMail({ ...msg, smtp: { host: '127.0.0.1', port: 1, from: 'w4h@example.org' } }), { code: 'ESOCKET', message: /ECONNREFUSED 127\.0\.0\.1:1/ });
  assert.equal(seen.length, 0);
});

test('a relay refusal answered with 200 and ok:false is an error; its warning goes to the server log only', async (t) => {
  const warn = t.mock.method(console, 'warn', () => {});
  stubFetch({ ok: false, status: 403, error: 'Recipient x.org is not on the W4H relay’s allowed list', warning: 'the relay Sheet has no Log tab' });
  setEnv(RELAY_ENV);
  await assert.rejects(sendMail(msg), { code: 'W4H_RELAY', status: 403, message: /^W4H mail relay: Recipient x\.org is not on the W4H relay’s allowed list$/ });
  assert.equal(warn.mock.callCount(), 1);
  assert.equal(warn.mock.calls[0].arguments[0], 'W4H mail relay: refused, and the relay Sheet has no Log tab');
});

test('container relay: 202 with message_id is a send; a 429 keeps its status after one request', async () => {
  setEnv({ W4H_MAIL_RELAY_URL: 'https://relay.example.org', W4H_MAIL_RELAY_TOKEN: 'w4hmr_x_y' });
  stubFetch({ ok: true, message_id: '<m@x>' }, 202);
  assert.deepEqual(await sendMail(msg), { messageId: '<m@x>', via: 'relay' });
  const seen = stubFetch({ error: 'Daily email limit reached' }, 429);
  await assert.rejects(sendMail(msg), { code: 'W4H_RELAY', status: 429 });
  assert.equal(seen.length, 1);
});

const netError = (code) => new TypeError('fetch failed', { cause: Object.assign(new Error(`${code} relay`), { code }) });

test('no retries: one request each; only a DNS failure or a refused or unreachable host says "could not be reached", a timeout or broken connection says the message may still arrive', async () => {
  setEnv(RELAY_ENV);
  const cases = [
    [() => new Response('<html><title>Server error</title></html>', { status: 500 }), 500, /answered HTTP 500/, undefined],
    [() => { throw new DOMException('The operation was aborted due to timeout', 'TimeoutError'); }, 504, /within 30 s; the message may still arrive/, true],
    [() => { throw netError('ECONNREFUSED'); }, 502, /could not be reached \(ECONNREFUSED relay\)$/, undefined],
    [() => { throw netError('ECONNRESET'); }, 502, /did not answer \(ECONNRESET relay\); the message may still arrive/, true],
  ];
  for (const [reply, status, message, mayHaveSent] of cases) {
    let calls = 0;
    globalThis.fetch = async () => { calls++; return reply(); };
    const err = await sendMail(msg).then(() => assert.fail('sent'), (e) => e);
    assert.equal(err.code, 'W4H_RELAY');
    assert.equal(err.status, status);
    assert.match(err.message, message);
    assert.equal(err.mayHaveSent, mayHaveSent, err.message);
    assert.equal(calls, 1);
  }
});

test("a send with the relay's warning is just sent; the warning goes to the server log", async (t) => {
  const warn = t.mock.method(console, 'warn', () => {});
  stubFetch({ ok: true, message_id: null, warning: 'the relay Sheet has no Log tab' });
  setEnv(RELAY_ENV);
  assert.deepEqual(await sendMail(msg), { messageId: null, via: 'relay' });
  assert.equal(warn.mock.callCount(), 1);
  assert.equal(warn.mock.calls[0].arguments[0], 'W4H mail relay: sent, but the relay Sheet has no Log tab');
});

test("a failure after Google's 302 (the script has run) says the message may still arrive: a no-connection code or an error page", async () => {
  setEnv(RELAY_ENV);
  const cases = [
    [() => { throw netError('ENOTFOUND'); }, /did not answer \(ENOTFOUND relay\); the message may still arrive/],
    [() => new Response('<html><title>Error</title></html>', { status: 500 }), /answered HTTP 500 without a send result \("Error"\); the message may still arrive/],
  ];
  for (const [echo, message] of cases) {
    const urls = [];
    globalThis.fetch = async (url) => {
      urls.push(String(url));
      if (urls.length === 1) return new Response(null, { status: 302, headers: { location: 'https://script.googleusercontent.com/macros/echo?k=1' } });
      return echo();
    };
    const err = await sendMail(msg).then(() => assert.fail('sent'), (e) => e);
    assert.deepEqual(urls, [APPS_SCRIPT, 'https://script.googleusercontent.com/macros/echo?k=1']);
    assert.equal(err.status, 502);
    assert.match(err.message, message);
    assert.equal(err.mayHaveSent, true);
  }
});

test('a 200 HTML page (Google auth) is an error, not a sent mail', async () => {
  globalThis.fetch = async () => new Response('<html>Sign in</html>', { status: 200, headers: { 'content-type': 'text/html' } });
  setEnv(RELAY_ENV);
  await assert.rejects(sendMail(msg), { code: 'W4H_RELAY' });
});

test('a 200 health JSON without message_id is not treated as a send', async () => {
  stubFetch({ ok: true, service: 'w4h-mail-relay', version: '2026-12-04.1' });
  setEnv(RELAY_ENV);
  await assert.rejects(sendMail(msg), { code: 'W4H_RELAY' });
});
