// Loads Code.gs into a VM with mocked Google services (Sheets, MailApp, …). Sends nothing.
import fs from 'node:fs';
import vm from 'node:vm';
import crypto from 'node:crypto';

class Range { constructor(sh, r, c, nr, nc) { Object.assign(this, { sh, r, c, nr, nc }); }
  getValues() { const out = []; for (let i = 0; i < this.nr; i++) { const row = this.sh.rows[this.r - 1 + i] || []; out.push(Array.from({ length: this.nc }, (_, j) => row[this.c - 1 + j] ?? '')); } return out; }
  setValue(v) { this.sh.rows[this.r - 1][this.c - 1] = v; }
  setValues(vs) { vs.forEach((v, i) => { const row = (this.sh.rows[this.r - 1 + i] ||= []); v.forEach((x, j) => { row[this.c - 1 + j] = x; }); }); } }
class Sheet { constructor() { this.rows = []; this.failWrites = false; } getLastRow() { return this.rows.length; }
  appendRow(r) { if (this.failWrites) throw new Error('Sheets write failed'); this.rows.push([...r]); }
  getRange(r, c, nr = 1, nc = 1) { return new Range(this, r, c, nr, nc); } setFrozenRows() {} }

/**
 * A fresh relay: `ctx` holds Code.gs's globals, `sent` every MailApp.sendEmail call, and
 * `state` steers the services: `quota` and `sendThrows` (MailApp), `propsThrow` (setProperties), `propsReadThrow` (getProperty),
 * `lockBusy` and `onLock` (LockService), `uuids` (what getUuid returns first). A sheet's `failWrites` makes its appendRow throw. `errors` collects
 * console.error lines (Executions in Apps Script). `post(body)` calls doPost the way the web app
 * receives a JSON POST and returns the parsed answer.
 */
export function loadRelay() {
  const sheets = {};
  const ss = { getSheetByName: (n) => sheets[n] || null, insertSheet: (n) => (sheets[n] = new Sheet()) };
  const sent = [];
  const errors = [];
  const state = { quota: 100, sendThrows: false, propsThrow: false, propsReadThrow: false, lockBusy: false, onLock: null, uuids: [] };
  const props = new Map();
  const ctx = {
    SpreadsheetApp: { getActiveSpreadsheet: () => ss },
    MailApp: {
      sendEmail: (to, s, b, o) => { if (state.sendThrows) throw new Error('quota'); state.quota -= to.split(',').length; sent.push({ to, s, b, o }); },
      getRemainingDailyQuota: () => state.quota,
    },
    Utilities: {
      DigestAlgorithm: { SHA_256: 'sha256' }, Charset: { UTF_8: 'utf8' },
      computeDigest: (alg, text) => [...crypto.createHash('sha256').update(text, 'utf8').digest()].map((b) => (b > 127 ? b - 256 : b)),
      getUuid: () => state.uuids.shift() || crypto.randomUUID(),
      // Strict like Apps Script, which throws on input that is not base64.
      base64Decode: (s) => { if (s.length % 4 || !/^[A-Za-z0-9+/]*={0,2}$/.test(s)) throw new Error('Could not decode string.'); return [...Buffer.from(s, 'base64')]; },
      newBlob: (bytes, type, name) => ({ bytes, type, name }),
    },
    PropertiesService: { getScriptProperties: () => ({
      getProperty: (k) => { if (state.propsReadThrow) throw new Error('Properties read failed'); return props.get(k) ?? null; },
      setProperties: (o) => { if (state.propsThrow) throw new Error('Properties write failed'); for (const [k, v] of Object.entries(o)) props.set(k, v); },
    }) },
    // `onLock` runs once inside tryLock: a request that arrives while this one waits for the lock.
    LockService: { getScriptLock: () => ({ tryLock: () => { const f = state.onLock; state.onLock = null; if (f) f(); return !state.lockBusy; }, releaseLock() {} }) },
    ContentService: { MimeType: { JSON: 'json' }, createTextOutput: (t) => ({ t, setMimeType() { return this; } }) },
    console: { ...console, error: (...a) => errors.push(a.map(String).join(' ')) },
  };
  vm.createContext(ctx);
  vm.runInContext(fs.readFileSync(new URL('./Code.gs', import.meta.url), 'utf8'), ctx);
  const post = (body) => JSON.parse(ctx.doPost({ postData: { contents: typeof body === 'string' ? body : JSON.stringify(body) } }).t);
  return { ctx, sheets, sent, props, state, errors, post };
}
