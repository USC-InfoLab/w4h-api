/**
 * W4H mail relay as a Google Apps Script web app (ADR-031 §7).
 *
 * Bind this script to a Google Sheet in the W4H Gmail account (Extensions → Apps Script).
 * It sends mail as that account, so no Gmail password exists anywhere. Everything the
 * W4H team manages lives in the Sheet:
 *   Testers  — one row per pilot install: id, name, token hash, daily limit, active, extra allowed
 *   Allowed  — recipient domains (usc.edu) or single addresses allowed for every install
 *   Log      — metadata only: time, tester id, outcome, recipient count, domains, attachment count.
 *              Never subjects, bodies or addresses.
 * Menu "W4H relay" issues and revokes tokens. Edits to the Sheet apply to the next email.
 *
 * Request (POST, JSON): { token, to, subject, text?, html?, reply_to?,
 *                         attachments?: [{ filename, content_type, content_base64 }] }
 * Answer (always HTTP 200 from Apps Script): { ok: true, message_id } or { ok: false, status, error }.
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
var RELAY_VERSION = '2026-12-02.1';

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
  if (!sheet || sheet.getLastRow() < 2) return [];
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
  // Sheets turns an id with no letter other than e (01234567, 123e4567) into a number, and that
  // token would never match again: every id gets at least one of a-d or f.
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
  if (!sheet || sheet.getLastRow() < 2) return [];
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
  var list = Array.isArray(body.attachments) ? body.attachments.slice(0, MAX_ATTACHMENTS) : [];
  for (var j = 0; j < list.length; j++) {
    var a = list[j] || {};
    var filename = String(a.filename || '').trim();
    if (!filename || filename.length > 200 || !/^[\w.\- ]+$/.test(filename)) return fail(400, 'Invalid attachment filename');
    var type = String(a.content_type || 'application/octet-stream');
    if (!/^[\w.+-]+\/[\w.+-]+(;\s*charset=[\w-]+)?$/i.test(type)) return fail(400, 'Invalid attachment content_type');
    var bytes = Utilities.base64Decode(String(a.content_base64 || ''));
    total += bytes.length;
    if (total > MAX_ATTACHMENT_BYTES) return fail(413, 'Attachments too large');
    blobs.push(Utilities.newBlob(bytes, type.split(';')[0], filename));
  }
  return { ok: true, to: to, subject: subject, text: body.text ? String(body.text) : '', html: body.html ? String(body.html) : '', replyTo: replyTo, blobs: blobs };
}

// ---------------------------------------------------------------------------
// Daily counts per tester: one Script Property per tester, "usage:<id>" = "<UTC day>:<recipients>".
// Gmail's own quota is the global cap.
// ---------------------------------------------------------------------------

/** Never throws: a Log that cannot be written must not change the answer. */
function logRow(testerId, outcome, msg) {
  try {
    var sheet = SpreadsheetApp.getActiveSpreadsheet().getSheetByName(SHEET_LOG);
    if (!sheet) return;
    var to = msg && msg.to ? msg.to : [];
    var domains = to.map(function (a) { return a.split('@')[1].toLowerCase(); })
      .filter(function (d, i, arr) { return arr.indexOf(d) === i; });
    sheet.appendRow([new Date().toISOString(), testerId || '', outcome, to.length, domains.join(' '), msg && msg.blobs ? msg.blobs.length : 0]);
  } catch (e) {
    console.error('W4H relay: could not write the Log row for ' + outcome + ': ' + e);
  }
}

function json(obj) {
  return ContentService.createTextOutput(JSON.stringify(obj)).setMimeType(ContentService.MimeType.JSON);
}

function handleSend(body) {
  var tester = authenticate(body && body.token);
  if (!tester) {
    logRow('', 'unauthorized', null);
    return fail(401, 'Invalid or revoked relay token');
  }
  var msg = validateMessage(body, tester);
  if (!msg.ok) {
    logRow(tester.id, 'rejected_' + msg.status, null);
    return msg;
  }

  // tryLock, not waitLock: a wait that ends after the API's 30 s timeout would send a message the
  // user was told had failed.
  var lock = LockService.getScriptLock();
  if (!lock.tryLock(10000)) {
    logRow(tester.id, 'busy', msg);
    return fail(503, 'The relay is busy; try again in a minute');
  }
  try {
    var props = PropertiesService.getScriptProperties();
    var key = 'usage:' + tester.id;
    var day = new Date().toISOString().slice(0, 10);
    var saved = String(props.getProperty(key) || '').split(':');
    var used = saved[0] === day ? Number(saved[1]) || 0 : 0;
    if (used + msg.to.length > tester.daily_limit || MailApp.getRemainingDailyQuota() < msg.to.length) {
      logRow(tester.id, 'rate_limited', msg);
      return fail(429, 'Daily email limit reached for this installation; try again tomorrow');
    }
    var options = { name: SENDER_NAME };
    if (msg.html) options.htmlBody = msg.html;
    if (msg.replyTo) options.replyTo = msg.replyTo;
    if (msg.blobs.length) options.attachments = msg.blobs;
    try {
      MailApp.sendEmail(msg.to.join(','), msg.subject, msg.text || ' ', options);
    } catch (e) {
      console.error('W4H relay: send failed for ' + tester.id + ': ' + e);
      logRow(tester.id, 'send_error', msg);
      return fail(502, 'The relay could not send the message');
    }
    // The message is sent: from here on nothing may turn the answer into an error, or the user
    // would send it again.
    try {
      props.setProperty(key, day + ':' + (used + msg.to.length));
    } catch (e) {
      console.error('W4H relay: sent, but could not record usage for ' + tester.id + ': ' + e);
    }
    logRow(tester.id, 'sent', msg);
    return { ok: true, message_id: null };
  } finally {
    lock.releaseLock();
  }
}

function doPost(e) {
  var body;
  try {
    body = JSON.parse((e && e.postData && e.postData.contents) || '{}');
  } catch (err) {
    return json(fail(400, 'Body must be JSON'));
  }
  try {
    return json(handleSend(body));
  } catch (err) {
    console.error('W4H relay: ' + (err && err.stack || err));
    return json(fail(500, 'Internal error'));
  }
}

function doGet() {
  return json({ ok: true, service: 'w4h-mail-relay', version: RELAY_VERSION });
}
