import { randomUUID } from 'node:crypto';
import nodemailer from 'nodemailer';

function parseBoolean(value, fallback = false) {
  if (value === undefined || value === null || value === '') {
    return fallback;
  }
  return String(value).toLowerCase() === 'true';
}

function getMailerConfig(overrides = null) {
  const fromEnv = {
    host: process.env.SMTP_HOST || '',
    port: process.env.SMTP_PORT || '587',
    secure: parseBoolean(process.env.SMTP_SECURE, false),
    user: process.env.SMTP_USER || '',
    pass: process.env.SMTP_PASS || '',
    from: process.env.SMTP_FROM || '',
    replyTo: process.env.SMTP_REPLY_TO || ''
  };

  if (!overrides || typeof overrides !== 'object') {
    return fromEnv;
  }

  const pass =
    overrides.password !== undefined && overrides.password !== null && overrides.password !== ''
      ? String(overrides.password)
      : (overrides.pass !== undefined && overrides.pass !== null && overrides.pass !== ''
        ? String(overrides.pass)
        : fromEnv.pass);

  return {
    host: overrides.host != null && String(overrides.host).trim() !== ''
      ? String(overrides.host).trim()
      : fromEnv.host,
    port: overrides.port != null && String(overrides.port).trim() !== ''
      ? String(overrides.port).trim()
      : fromEnv.port,
    secure: overrides.secure !== undefined && overrides.secure !== null
      ? !!overrides.secure
      : fromEnv.secure,
    user: overrides.user != null
      ? String(overrides.user).trim()
      : fromEnv.user,
    pass,
    from: overrides.from != null && String(overrides.from).trim() !== ''
      ? String(overrides.from).trim()
      : fromEnv.from,
    replyTo: overrides.replyTo != null
      ? String(overrides.replyTo).trim()
      : fromEnv.replyTo
  };
}

function isSmtpConfigured(cfg = null) {
  const c = cfg || getMailerConfig();
  return !!(c.host && c.port && c.from);
}

/**
 * W4H mail relay (ADR-031 §7): pilot installs send through the W4H team's relay with their
 * own revocable token, so the Gmail password never reaches a tester's computer. Used only
 * when no SMTP server is saved in Settings. Empty values count as unset.
 */
function getRelayConfig() {
  const url = String(process.env.W4H_MAIL_RELAY_URL || '').trim().replace(/\/+$/, '');
  const token = String(process.env.W4H_MAIL_RELAY_TOKEN || '').trim();
  return { url, token, configured: !!(url && token) };
}

/**
 * Where to POST relay mail, from the path of W4H_MAIL_RELAY_URL. An Apps Script web app is
 * posted to at …/exec itself (POST …/exec/v1/send gets Google's 401 sign-in page). The
 * container relay serves <base>/v1/send; a URL that already ends in /v1/send is kept.
 */
function relayEndpoint(base) {
  let u = null;
  let cause;
  try {
    u = new URL(base);
  } catch (e) {
    cause = e;
  }
  // "relay:8080" parses (as scheme "relay:"), but only http(s) can be fetched.
  if (!u || !/^https?:$/.test(u.protocol)) {
    throw Object.assign(
      new Error("W4H_MAIL_RELAY_URL is not a valid URL (expected http(s)://…/exec or the container relay's base address)", { cause }),
      { code: 'W4H_RELAY' }
    );
  }
  const path = u.pathname.replace(/\/+$/, '');
  u.pathname = /\/(exec|v1\/send)$/.test(path) ? path : `${path}/v1/send`;
  return u.href;
}

/** 'smtp' when an SMTP server is saved, else 'relay' when the relay is set, else null. */
function mailVia() {
  if (isSmtpConfigured()) return 'smtp';
  if (getRelayConfig().configured) return 'relay';
  return null;
}

/**
 * Can this install send mail? With cfg (an SMTP form being tested), checks that SMTP form only.
 * Without cfg, saved SMTP or the relay both count.
 */
function isMailerConfigured(cfg = null) {
  if (cfg) return isSmtpConfigured(cfg);
  return mailVia() !== null;
}

function createTransporter(overrides = null) {
  const cfg = getMailerConfig(overrides);

  if (!isSmtpConfigured(cfg)) {
    throw new Error('SMTP is not configured (host, port, and from are required)');
  }

  const transport = {
    host: cfg.host,
    port: Number(cfg.port),
    secure: cfg.secure,
    // Port 587 is STARTTLS: refuse to send the password if the server does not encrypt.
    requireTLS: !cfg.secure && Number(cfg.port) === 587
  };

  if (cfg.user || cfg.pass) {
    transport.auth = {
      user: cfg.user,
      pass: cfg.pass
    };
  }

  return nodemailer.createTransport(transport);
}

function toBase64(content) {
  if (Buffer.isBuffer(content)) return content.toString('base64');
  if (content instanceof Uint8Array) return Buffer.from(content).toString('base64');
  return Buffer.from(String(content ?? ''), 'utf8').toString('base64');
}

async function sendViaRelay({ to, subject, text, html, attachments }) {
  const relay = getRelayConfig();
  const endpoint = relayEndpoint(relay.url);
  const replyTo = String(process.env.SMTP_REPLY_TO || '').trim();
  const payload = JSON.stringify({
    token: relay.token,
    // Sent again unchanged on a retry: the Apps Script relay answers a request_id it already sent
    // as sent, without sending it again.
    request_id: randomUUID(),
    to,
    subject,
    text,
    html,
    ...(replyTo ? { reply_to: replyTo } : {}),
    ...(attachments?.length
      ? {
        attachments: attachments.map((a) => ({
          filename: a.filename,
          content_type: a.contentType || 'application/octet-stream',
          content_base64: toBase64(a.content),
        })),
      }
      : {}),
  });
  const signal = AbortSignal.timeout(30_000); // one deadline for both attempts
  // One retry, Apps Script only: after no connection, a dropped connection, the relay's 500 or 503
  // busy, or a page that is not the relay's JSON. If the first attempt did send, Code.gs answers the
  // repeated request_id as sent. ponytail: a send it could not record (sent_unrecorded, or a cut-off
  // between send and record) can go out twice; rare. Not after the timeout, nor after a send_error
  // (502). The container relay ignores request_id, so a retry there could send twice.
  const attempts = new URL(endpoint).pathname.endsWith('/exec') ? 2 : 1;
  let unanswered = false;
  for (let attempt = 1; ; attempt++) {
    try {
      return await postToRelay(endpoint, relay.token, payload, signal);
    } catch (err) {
      // An earlier attempt with no answer may still be sending (it holds the relay's lock).
      if (unanswered && !err.unanswered) err.message += '; an earlier attempt got no answer, so the message may still arrive: check before sending it again';
      if (attempt >= attempts || !err.retryable) throw err;
      console.warn(`W4H mail relay: attempt ${attempt} failed (${err.status}): ${err.message}; retrying`);
      unanswered = !!err.unanswered;
    }
  }
}

// Errors from connecting, before any request reached the relay.
const CONNECT_ERRORS = new Set(['ECONNREFUSED', 'ENOTFOUND', 'EAI_AGAIN', 'EHOSTUNREACH', 'ENETUNREACH', 'UND_ERR_CONNECT_TIMEOUT']);

async function postToRelay(endpoint, token, payload, signal) {
  let res;
  let raw;
  try {
    res = await fetch(endpoint, {
      method: 'POST',
      // Token in the header for the container relay and in the body for the Apps Script relay,
      // which cannot read request headers.
      headers: { 'content-type': 'application/json', authorization: `Bearer ${token}` },
      body: payload,
      signal,
    });
    raw = await res.text();
  } catch (e) {
    // No answer. Only a failure to connect means nothing was sent; after a timeout or a dropped
    // connection the relay may still send, so say so rather than invite a resend.
    const timedOut = e?.name === 'TimeoutError';
    const detail = e?.cause?.message || e?.message;
    const notReached = !res && CONNECT_ERRORS.has(e?.cause?.code);
    const err = new Error(timedOut
      ? 'W4H mail relay did not answer within 30 s; the message may still arrive, so check before sending it again'
      : notReached
        ? `W4H mail relay could not be reached (${detail})`
        : `W4H mail relay connection dropped before it answered (${detail}); the message may still arrive, so check before sending it again`, { cause: e });
    err.status = timedOut ? 504 : 502;
    err.code = 'W4H_RELAY';
    err.unanswered = !notReached;
    err.retryable = !timedOut;
    throw err;
  }
  let parsed = null;
  try {
    parsed = JSON.parse(raw);
  } catch {
    /* not JSON: a page from Google or a proxy */
  }
  const body = parsed && typeof parsed === 'object' ? parsed : {};
  // A working Apps Script relay answers 200 (after a 302 redirect) even when it refuses; its outcome is in the body.
  // Success is only the relay's send answer, {ok:true, message_id}. Google's own pages ("Authorization is required")
  // also come back as 200, and so does the health answer of GET /exec, which a redirect that turns the POST into a
  // GET would reach.
  if (!res.ok || body.ok !== true || !('message_id' in body)) {
    let message = body.error ? `W4H mail relay: ${body.error}` : `W4H mail relay answered HTTP ${res.status} without a send result`;
    if (parsed === null) {
      const page = (/<title>([^<]*)<\/title>/i.exec(raw)?.[1] || raw.replace(/<[^>]*>/g, ' ')).replace(/\s+/g, ' ').trim().slice(0, 120);
      message += `${page ? ` ("${page}")` : ''}. If this is Google's "Authorization is required" page, the relay's owner must open the Apps Script project and approve its permissions`;
    }
    const err = new Error(message);
    err.status = body.status || (res.ok ? 502 : res.status);
    err.code = 'W4H_RELAY';
    // Code.gs's 503 and 500 come before any send (or after one it recorded); a page that is not its
    // JSON never reached it or its answer was lost (a repeated request_id is then answered as sent).
    err.retryable = parsed === null || body.status === 500 || body.status === 503;
    throw err;
  }
  return { messageId: body.message_id || null, via: 'relay' };
}

async function sendMail({ to, subject, text, html, attachments, smtp = null }) {
  // An explicit SMTP form (Settings → Send test) always uses SMTP. Otherwise: saved SMTP, then relay.
  if (!smtp && !isSmtpConfigured() && getRelayConfig().configured) {
    return sendViaRelay({ to, subject, text, html, attachments });
  }
  const cfg = getMailerConfig(smtp);
  const transporter = createTransporter(smtp);

  return transporter.sendMail({
    from: cfg.from,
    to,
    subject,
    text,
    html,
    ...(attachments?.length ? { attachments } : {}),
    ...(cfg.replyTo ? { replyTo: cfg.replyTo } : {})
  });
}

export { getMailerConfig, getRelayConfig, isMailerConfigured, isSmtpConfigured, mailVia, relayEndpoint, sendMail };
