import { test, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { mailVia, relayEndpoint, sendMail } from './mailer.js';

const KEYS = ['SMTP_HOST', 'SMTP_PORT', 'SMTP_FROM', 'SMTP_REPLY_TO', 'W4H_MAIL_RELAY_URL', 'W4H_MAIL_RELAY_TOKEN'];
const saved = Object.fromEntries(KEYS.map((k) => [k, process.env[k]]));
const realFetch = globalThis.fetch;

function setEnv(values) {
  for (const k of KEYS) delete process.env[k];
  Object.assign(process.env, values);
}

afterEach(() => {
  for (const k of KEYS) {
    if (saved[k] === undefined) delete process.env[k];
    else process.env[k] = saved[k];
  }
  globalThis.fetch = realFetch;
});

test('Apps Script web app URLs are posted to as given (…/exec)', () => {
  const urls = [
    'https://script.google.com/macros/s/ABC/exec',
    'https://script.google.com/a/macros/usc.edu/s/ABC/exec',
    'https://script.google.com/macros/s/ABC/exec?path=',
  ];
  for (const url of urls) assert.equal(relayEndpoint(url), url);
  assert.equal(relayEndpoint('https://script.google.com/macros/s/ABC/exec/'), 'https://script.google.com/macros/s/ABC/exec');
});

test('container relay URLs get /v1/send', () => {
  assert.equal(relayEndpoint('https://relay.example.org'), 'https://relay.example.org/v1/send');
  assert.equal(relayEndpoint('http://127.0.0.1:8080/'), 'http://127.0.0.1:8080/v1/send');
  assert.equal(relayEndpoint('https://relay.example.org/w4h'), 'https://relay.example.org/w4h/v1/send');
});

test('a relay URL that is not a URL throws an error naming the setting', () => {
  assert.throws(() => relayEndpoint('script.google.com/macros/s/ABC/exec'), {
    code: 'W4H_RELAY',
    message: /W4H_MAIL_RELAY_URL is not a valid URL/,
  });
});

test('saved SMTP wins over the relay; relay used only without SMTP', () => {
  setEnv({ W4H_MAIL_RELAY_URL: 'https://script.google.com/macros/s/ABC/exec', W4H_MAIL_RELAY_TOKEN: 'w4hmr_x_y' });
  assert.equal(mailVia(), 'relay');
  setEnv({ SMTP_HOST: 'smtp.example.org', SMTP_FROM: 'w4h@example.org', W4H_MAIL_RELAY_URL: 'https://r.example.org', W4H_MAIL_RELAY_TOKEN: 't' });
  assert.equal(mailVia(), 'smtp');
});

test('sendMail posts to the endpoint matching the relay type', async () => {
  const seen = [];
  globalThis.fetch = async (url, init) => {
    seen.push({ url: String(url), body: JSON.parse(init.body) });
    return new Response(JSON.stringify({ ok: true, message_id: null }), { status: 200 });
  };
  const msg = { to: 'a@usc.edu', subject: 's', text: 't' };

  setEnv({ W4H_MAIL_RELAY_URL: 'https://script.google.com/macros/s/ABC/exec', W4H_MAIL_RELAY_TOKEN: 'w4hmr_x_y' });
  assert.deepEqual(await sendMail(msg), { messageId: null, via: 'relay' });
  setEnv({ W4H_MAIL_RELAY_URL: 'https://relay.example.org/', W4H_MAIL_RELAY_TOKEN: 'w4hmr_x_y' });
  await sendMail(msg);

  assert.deepEqual(seen.map((s) => s.url), [
    'https://script.google.com/macros/s/ABC/exec',
    'https://relay.example.org/v1/send',
  ]);
  assert.equal(seen[0].body.token, 'w4hmr_x_y'); // Apps Script reads the token from the body
});
