/**
 * W4H mail relay as a Google Apps Script web app (ADR-031 §7).
 *
 * Bind this script to a Google Sheet in the W4H Gmail account (Extensions → Apps Script).
 * It sends mail as that account, so no Gmail password exists anywhere. Everything the
 * W4H team manages lives in the Sheet:
 *   Testers  — one row per pilot install: id, name, token hash, daily limit, active, extra allowed
 *   Allowed  — recipient domains (usc.edu) or single addresses allowed for every install
 *   Log      — one row per request: time, tester id (for `unauthorized` and `error`, the id the token names), outcome,
 *              recipient count, recipient domains, attachment count. Never subjects, bodies or addresses.
 * Menu "W4H relay" issues and revokes tokens. Edits to the Sheet apply to the next email.
 *
 * Request (POST, JSON): { token, to, subject, text?, html?, reply_to?,
 *                         attachments?: [{ filename, content_type, content_base64 }] }
 * Answer (always HTTP 200 from Apps Script): { ok: true, message_id: null } or { ok: false, status, error }.
 * The API counts a send only when `message_id` is present, so keep the key. Either answer may carry
 * `warning`: after a send, the daily count or the Log row could not be written; after a refusal, the Log row.
 * The warning is logged (Executions here, the API's log there), never shown to the tester.
 * Every request also writes one line to Executions, `W4H relay: {...}`: the Log row's fields plus the answer's
 * status, error and warning (INFO for a clean send, ERROR otherwise), so whose request failed and why is there
 * even when the Log tab is not. Executions shows that text only for runs it has logs for: with the default Cloud
 * project, not for the testers' anonymous web app calls (the Log tab is what the team can always read).
 * GET answers { ok: true, service, version }.
 */

var SHEET_TESTERS = 'Testers';
var SHEET_ALLOWED = 'Allowed';
var SHEET_LOG = 'Log';
var TESTER_HEADERS = ['id', 'name', 'token_sha256', 'daily_limit', 'active', 'extra_allowed', 'created_at', 'revoked_at'];
var DEFAULT_DAILY_LIMIT = 30;
var MAX_RECIPIENTS = 10;
var MAX_ATTACHMENTS = 5;
var MAX_ATTACHMENT_BYTES = 8 * 1024 * 1024;
var SENDER_NAME = 'W4H Pilot';
// Bump on every change (yyyy-mm-dd.n). GET on the /exec URL answers it, which shows the code a
// deployment serves after `clasp update-deployment` (see README.md).
var RELAY_VERSION = '2026-12-04.1';

// ---------------------------------------------------------------------------
// Sheet setup and menu
// ---------------------------------------------------------------------------

function onOpen() {
  SpreadsheetApp.getUi()
    .createMenu('W4H relay')
    .addItem('Set up sheets', 'setupSheets')
    .addItem('Issue token for a tester…', 'issueTokenFromMenu')
    .addItem('Revoke a tester…', 'revokeFromMenu')
    .addItem('Show today\u2019s remaining Gmail quota', 'showQuota')
    .addToUi();
}

function setupSheets() {
  var ss = SpreadsheetApp.getActiveSpreadsheet();
  var testers = ss.getSheetByName(SHEET_TESTERS) || ss.insertSheet(SHEET_TESTERS);
  if (testers.getLastRow() === 0) {
    testers.appendRow(TESTER_HEADERS);
    testers.setFrozenRows(1);
  }
  var allowed = ss.getSheetByName(SHEET_ALLOWED) || ss.insertSheet(SHEET_ALLOWED);
  if (allowed.getLastRow() === 0) {
    allowed.appendRow(['domain_or_address', 'note']);
    allowed.appendRow(['usc.edu', 'All USC addresses, including subdomains such as med.usc.edu']);
    allowed.setFrozenRows(1);
  }
  var log = ss.getSheetByName(SHEET_LOG) || ss.insertSheet(SHEET_LOG);
  if (log.getLastRow() === 0) {
    log.appendRow(['time', 'tester_id', 'outcome', 'recipients', 'domains', 'attachments']);
    log.setFrozenRows(1);
  }
  return 'ok';
}

function issueTokenFromMenu() {
  var ui = SpreadsheetApp.getUi();
  var r = ui.prompt('Issue token', 'Who is this for? (for example "Dr. Rivera, Keck")', ui.ButtonSet.OK_CANCEL);
  if (r.getSelectedButton() !== ui.Button.OK || !r.getResponseText().trim()) return;
  var token = issueToken(r.getResponseText().trim());
  ui.alert(
    'Token issued (shown once)',
    'Put this line in the tester\u2019s kit .env, next to W4H_MAIL_RELAY_URL:\n\nW4H_MAIL_RELAY_TOKEN=' + token,
    ui.ButtonSet.OK
  );
}

function revokeFromMenu() {
  var ui = SpreadsheetApp.getUi();
  var r = ui.prompt('Revoke tester', 'Tester id (column A of Testers):', ui.ButtonSet.OK_CANCEL);
  if (r.getSelectedButton() !== ui.Button.OK) return;
  ui.alert(revokeToken(r.getResponseText().trim()) ? 'Revoked. It stops working on the next email.' : 'No tester with that id.');
}

function showQuota() {
  SpreadsheetApp.getUi().alert('Recipients Gmail still allows today: ' + MailApp.getRemainingDailyQuota());
}

// ---------------------------------------------------------------------------
// Tokens: `w4hmr_<id>_<secret>`; the Sheet stores sha256(secret) only.
// ---------------------------------------------------------------------------

function sha256Hex(text) {
  var bytes = Utilities.computeDigest(Utilities.DigestAlgorithm.SHA_256, text, Utilities.Charset.UTF_8);
  return bytes.map(function (b) { return ('0' + (b & 0xff).toString(16)).slice(-2); }).join('');
}

function randomHex(n) {
  var s = '';
  while (s.length < n) s += Utilities.getUuid().replace(/-/g, '');
  return s.slice(0, n);
}

function testerRows() {
  var sheet = SpreadsheetApp.getActiveSpreadsheet().getSheetByName(SHEET_TESTERS);
  if (!sheet) throw new Error('the relay Sheet has no Testers tab');
  if (sheet.getLastRow() < 2) return [];
  var values = sheet.getRange(2, 1, sheet.getLastRow() - 1, TESTER_HEADERS.length).getValues();
  return values.map(function (v, i) {
    return {
      row: i + 2,
      id: String(v[0]).trim(),
      name: String(v[1]),
      sha256: String(v[2]).trim(),
      daily_limit: Number(v[3]) > 0 ? Number(v[3]) : DEFAULT_DAILY_LIMIT,
      active: v[4] === true || String(v[4]).toUpperCase() === 'TRUE',
      extra: String(v[5] || '').split(/[\s,;]+/).map(normalizeEntry).filter(String),
    };
  });
}

function issueToken(name) {
  setupSheets();
  var existing = testerRows().map(function (t) { return t.id; });
  var id;
  // Sheets stores an id that reads as a number as a number, and for some (01234567, 12345e67)
  // String() no longer gives the id back, so that token would never match: every id contains at least
  // one of a-d or f (an id of digits and e alone can read as a number).
  do { id = randomHex(8); } while (existing.indexOf(id) !== -1 || !/[a-df]/.test(id));
  var secret = randomHex(48);
  SpreadsheetApp.getActiveSpreadsheet().getSheetByName(SHEET_TESTERS).appendRow([
    id, name, sha256Hex(secret), DEFAULT_DAILY_LIMIT, true, '', new Date().toISOString(), '',
  ]);
  return 'w4hmr_' + id + '_' + secret;
}

function revokeToken(id) {
  var sheet = SpreadsheetApp.getActiveSpreadsheet().getSheetByName(SHEET_TESTERS);
  var t = testerRows().filter(function (r) { return r.id === id; })[0];
  if (!t) return false;
  sheet.getRange(t.row, 5).setValue(false);
  sheet.getRange(t.row, 8).setValue(new Date().toISOString());
  return true;
}

function authenticate(token) {
  var m = /^w4hmr_([a-f0-9]{8})_([A-Za-z0-9_-]{32,})$/.exec(String(token || '').trim());
  if (!m) return null;
  var t = testerRows().filter(function (r) { return r.id === m[1]; })[0];
  if (!t || !t.active || !t.sha256) return null;
  return sha256Hex(m[2]) === t.sha256 ? t : null;
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

var EMAIL_RE = /^[^\s@<>(),;:"\\]+@([a-z0-9-]+(\.[a-z0-9-]+)+)$/i;
var NO_CRLF = /^[^\r\n]*$/;

function allowedEntries() {
  var sheet = SpreadsheetApp.getActiveSpreadsheet().getSheetByName(SHEET_ALLOWED);
  if (!sheet) throw new Error('the relay Sheet has no Allowed tab');
  if (sheet.getLastRow() < 2) return [];
  return sheet.getRange(2, 1, sheet.getLastRow() - 1, 1).getValues()
    .map(function (v) { return normalizeEntry(v[0]); })
    .filter(String);
}

/** "@ucla.edu" and "ucla.edu" both mean the domain; "a@ucla.edu" is one address. */
function normalizeEntry(value) {
  return String(value || '').trim().toLowerCase().replace(/^@/, '');
}

/** An entry with "@" is one address; otherwise a domain, which also covers its subdomains. */
function isAllowed(address, entries) {
  var addr = address.toLowerCase();
  var domain = addr.split('@')[1];
  return entries.some(function (e) {
    if (e.indexOf('@') !== -1) return e === addr;
    return domain === e || domain.slice(-(e.length + 1)) === '.' + e;
  });
}

function fail(status, error) {
  return { ok: false, status: status, error: error };
}

function validateMessage(body, tester) {
  var to = (Array.isArray(body.to) ? body.to : [body.to])
    .map(function (s) { return String(s || '').trim(); }).filter(String);
  if (!to.length) return fail(400, 'to is required');
  if (to.length > MAX_RECIPIENTS) return fail(400, 'At most ' + MAX_RECIPIENTS + ' recipients');
  var entries = allowedEntries().concat(tester.extra);
  for (var i = 0; i < to.length; i++) {
    var m = EMAIL_RE.exec(to[i]);
    if (!m) return fail(400, 'Invalid recipient address');
    if (!isAllowed(to[i], entries)) {
      return fail(403, 'Recipient ' + m[1].toLowerCase() + ' is not on the W4H relay\u2019s allowed list');
    }
  }
  var subject = String(body.subject || '').trim();
  if (!subject || subject.length > 300 || !NO_CRLF.test(subject)) {
    return fail(400, 'subject is required (one line, at most 300 characters)');
  }
  if (!body.text && !body.html) return fail(400, 'text or html is required');
  var replyTo = body.reply_to ? String(body.reply_to).trim() : '';
  if (replyTo && (!EMAIL_RE.test(replyTo) || !NO_CRLF.test(replyTo))) return fail(400, 'Invalid reply_to');

  var blobs = [];
  var total = 0;
  var list = Array.isArray(body.attachments) ? body.attachments : [];
  if (list.length > MAX_ATTACHMENTS) return fail(400, 'At most ' + MAX_ATTACHMENTS + ' attachments');
  for (var j = 0; j < list.length; j++) {
    var a = list[j] || {};
    var filename = String(a.filename || '').trim();
    if (!filename || filename.length > 200 || !/^[\w.\- ]+$/.test(filename)) return fail(400, 'Invalid attachment filename');
    var type = String(a.content_type || 'application/octet-stream');
    if (!/^[\w.+-]+\/[\w.+-]+(;\s*charset=[\w-]+)?$/i.test(type)) return fail(400, 'Invalid attachment content_type');
    var bytes;
    try {
      bytes = Utilities.base64Decode(String(a.content_base64 || ''));
    } catch (e) {
      return fail(400, 'Invalid attachment content (not base64)');
    }
    total += bytes.length;
    if (total > MAX_ATTACHMENT_BYTES) return fail(413, 'Attachments too large');
    blobs.push(Utilities.newBlob(bytes, type.split(';')[0], filename));
  }
  return { ok: true, to: to, subject: subject, text: body.text ? String(body.text) : '', html: body.html ? String(body.html) : '', replyTo: replyTo, blobs: blobs };
}

// ---------------------------------------------------------------------------
// Daily counts per tester (Script Properties, UTC day). Gmail's own quota is the global cap.
// ---------------------------------------------------------------------------

// ponytail: one property per tester per day, never pruned; ~16k tester-days fit in Script Properties' 500 KB. Prune old keys if the pilot outgrows that.
function usageKey(id) {
  return 'usage:' + new Date().toISOString().slice(0, 10) + ':' + id;
}

/** The tester id a token names, before it is checked ('' if none): whose request a refused one was. */
function tokenId(token) {
  var m = /^w4hmr_([a-f0-9]{8})_/.exec(String(token || '').trim());
  return m ? m[1] : '';
}

/** Appends one Log row. Never throws; returns '' or the reason the row is missing. */
function logRow(row) {
  try {
    var sheet = SpreadsheetApp.getActiveSpreadsheet().getSheetByName(SHEET_LOG);
    if (!sheet) return 'the relay Sheet has no Log tab';
    sheet.appendRow(row);
    return '';
  } catch (e) {
    return 'the relay could not write its Log row (' + e.message + ')';
  }
}

/** Writes the request's Log row and its Executions line (a Log problem joins the warning), then returns the answer. */
function done(answer, testerId, outcome, msg) {
  var to = msg ? msg.to : [];
  var domains = to.map(function (a) { return a.split('@')[1].toLowerCase(); })
    .filter(function (d, i, arr) { return arr.indexOf(d) === i; }).join(' ');
  var attachments = msg ? msg.blobs.length : 0;
  var reason = logRow([new Date().toISOString(), testerId, outcome, to.length, domains, attachments]);
  if (reason) answer.warning = answer.warning ? answer.warning + '; ' + reason : reason;
  var line = 'W4H relay: ' + JSON.stringify({ tester_id: testerId, outcome: outcome, recipients: to.length, domains: domains,
    attachments: attachments, status: answer.status, error: answer.error, warning: answer.warning });
  if (answer.ok && !answer.warning) console.info(line); else console.error(line); // console.log would be DEBUG
  return answer;
}

function json(obj) {
  return ContentService.createTextOutput(JSON.stringify(obj)).setMimeType(ContentService.MimeType.JSON);
}

function handleSend(body) {
  var tester = authenticate(body && body.token);
  if (!tester) return done(fail(401, 'Invalid or revoked relay token'), tokenId(body && body.token), 'unauthorized', null);
  var msg = validateMessage(body, tester);
  if (!msg.ok) return done(msg, tester.id, 'rejected_' + msg.status, null);

  // Wait at most 10 s, under the API's 30 s timeout. tryLock, because waitLock throws when busy.
  var lock = LockService.getScriptLock();
  if (!lock.tryLock(10000)) return done(fail(503, 'The relay is busy; try again in a minute'), tester.id, 'busy', msg);
  try {
    var props = PropertiesService.getScriptProperties();
    var key = usageKey(tester.id);
    var used = Number(props.getProperty(key) || 0);
    if (used + msg.to.length > tester.daily_limit) {
      return done(fail(429, 'Daily email limit reached for this installation; try again tomorrow'), tester.id, 'rate_limited', msg);
    }
    if (MailApp.getRemainingDailyQuota() < msg.to.length) {
      return done(fail(429, 'The W4H relay has used up today\u2019s Gmail quota; try again tomorrow'), tester.id, 'gmail_quota', msg);
    }
    var options = { name: SENDER_NAME };
    if (msg.html) options.htmlBody = msg.html;
    if (msg.replyTo) options.replyTo = msg.replyTo;
    if (msg.blobs.length) options.attachments = msg.blobs;
    try {
      MailApp.sendEmail(msg.to.join(','), msg.subject, msg.text || ' ', options);
    } catch (e) {
      return done(fail(502, 'The relay could not send the message: ' + e.message), tester.id, 'send_error', msg);
    }
    // The message is sent: from here on a problem is a warning, never an error, or the user would send it again.
    var answer = { ok: true, message_id: null };
    try {
      props.setProperty(key, String(used + msg.to.length));
    } catch (e) {
      answer.warning = 'the relay could not add this message to the daily count (' + e.message + ')';
    }
    return done(answer, tester.id, 'sent', msg);
  } finally {
    try {
      lock.releaseLock();
    } catch (e) {
      // Apps Script frees the lock when the run ends; a throw here must not turn a sent message into an error.
      console.error('W4H relay: could not release the script lock (' + e.message + ')');
    }
  }
}

function doPost(e) {
  var body;
  try {
    body = JSON.parse((e && e.postData && e.postData.contents) || '{}');
  } catch (err) {
    return json(done(fail(400, 'Body must be JSON'), '', 'rejected_400', null));
  }
  try {
    return json(handleSend(body));
  } catch (err) {
    console.error(err.stack);
    return json(done(fail(500, 'The relay hit an internal error: ' + err.message), tokenId(body && body.token), 'error', null));
  }
}

function doGet() {
  return json({ ok: true, service: 'w4h-mail-relay', version: RELAY_VERSION });
}
