/**
 * Conversation-scoped prototype module files (AI-22 slice).
 * Private to the chat. Never executed. Zip export is how a person puts them on GitHub.
 */
import { query } from '../../db.js';

const MAX_FILES = 40;
const MAX_FILE_BYTES = 80_000;
const MAX_TOTAL_BYTES = 400_000;
const BANNED = /(^|\/)\.env(\.|$)|(^|\/)\.git(\/|$)|node_modules\//;

export function safeDraftPath(raw) {
  const s = String(raw || '').trim().replace(/\\/g, '/').replace(/^\/+/, '');
  if (!s || s.length > 180) throw new Error('Use a short relative file path (for example manifest.yaml).');
  if (s.includes('..') || s.startsWith('/') || BANNED.test(s)) {
    throw new Error('That path is not allowed in a prototype module.');
  }
  if (!/^[A-Za-z0-9._/-]+$/.test(s)) {
    const bad = [...new Set(s.replace(/[A-Za-z0-9._/-]/g, ''))]
      .map((c) => (c === ' ' ? 'a space' : `“${c}”`)).join(', ');
    throw new Error(`Cannot save “${s}”: the name has ${bad}. Use only letters, numbers, dots, dashes, underscores and / for folders.`);
  }
  return s;
}

async function requireConversation(ctx) {
  const id = String(ctx.conversationId || '').trim();
  if (!id) throw new Error('This chat has no conversation yet.');
  const res = await query(
    `SELECT id, draft_files FROM w4h.ai_conversations WHERE id = $1::uuid AND user_id = $2`,
    [id, ctx.user.id]
  );
  if (!res.rowCount) throw new Error('Conversation not found.');
  const files = res.rows[0].draft_files && typeof res.rows[0].draft_files === 'object'
    ? res.rows[0].draft_files
    : {};
  return { id: res.rows[0].id, files };
}

/** Paths only — never send file bodies on conversation JSON. Zip export has the contents. */
export function draftFileIndex(files) {
  const src = files && typeof files === 'object' ? files : {};
  return Object.fromEntries(Object.keys(src).map((path) => [path, true]));
}

export function publicFiles(files) {
  return Object.keys(files).sort().map((path) => ({
    path,
    bytes: Buffer.byteLength(String(files[path] || ''), 'utf8'),
  }));
}

export async function listModuleDraft(ctx) {
  const { files } = await requireConversation(ctx);
  const list = publicFiles(files);
  return {
    model: {
      files: list,
      note: 'Draft files in this chat. W4H will not run them. A team Admin can save them to the team.',
    },
    ui: { kind: 'module_draft', files: list },
    summary: list.length ? `Prototype module (${list.length} files)` : 'No prototype files yet',
  };
}

export async function readModuleFile(ctx, input) {
  const path = safeDraftPath(input.path);
  const { files } = await requireConversation(ctx);
  if (!Object.prototype.hasOwnProperty.call(files, path)) {
    throw new Error(`No prototype file ${path}.`);
  }
  const content = String(files[path] || '');
  return {
    model: { path, content, bytes: Buffer.byteLength(content, 'utf8') },
    summary: `Read ${path}`,
  };
}

export async function writeModuleFile(ctx, input) {
  const path = safeDraftPath(input.path);
  const content = String(input.content ?? '');
  if (Buffer.byteLength(content, 'utf8') > MAX_FILE_BYTES) {
    throw new Error(`Keep ${path} under ${MAX_FILE_BYTES} bytes.`);
  }
  const { id, files } = await requireConversation(ctx);
  const next = { ...files, [path]: content };
  const names = Object.keys(next);
  if (names.length > MAX_FILES) throw new Error(`A prototype can have at most ${MAX_FILES} files.`);
  const total = names.reduce((n, p) => n + Buffer.byteLength(String(next[p] || ''), 'utf8'), 0);
  if (total > MAX_TOTAL_BYTES) throw new Error('Prototype is too large. Remove a file or shorten one.');
  await query(
    `UPDATE w4h.ai_conversations SET draft_files = $2::jsonb, updated_at = NOW() WHERE id = $1::uuid`,
    [id, JSON.stringify(next)]
  );
  const list = publicFiles(next);
  return {
    model: { path, bytes: Buffer.byteLength(content, 'utf8'), files: list },
    ui: { kind: 'module_draft', files: list, written: path },
    summary: `Wrote ${path}`,
  };
}

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let i = 0; i < 256; i += 1) {
    let c = i;
    for (let k = 0; k < 8; k += 1) c = (c & 1) ? (0xEDB88320 ^ (c >>> 1)) : (c >>> 1);
    t[i] = c >>> 0;
  }
  return t;
})();

function crc32(buf) {
  let c = 0xFFFFFFFF;
  for (let i = 0; i < buf.length; i += 1) c = CRC_TABLE[(c ^ buf[i]) & 0xFF] ^ (c >>> 8);
  return (c ^ 0xFFFFFFFF) >>> 0;
}

function u16(n) {
  const b = Buffer.alloc(2);
  b.writeUInt16LE(n >>> 0, 0);
  return b;
}
function u32(n) {
  const b = Buffer.alloc(4);
  b.writeUInt32LE(n >>> 0, 0);
  return b;
}

/** Store-method zip of prototype text files. */
export function zipDraftFiles(files) {
  const locals = [];
  const centrals = [];
  let offset = 0;
  const names = Object.keys(files || {}).sort();
  for (const name of names) {
    const data = Buffer.from(String(files[name] ?? ''), 'utf8');
    const nameBuf = Buffer.from(name, 'utf8');
    const crc = crc32(data);
    const local = Buffer.concat([
      Buffer.from([0x50, 0x4b, 0x03, 0x04]),
      u16(20), u16(0), u16(0), u16(0), u16(0),
      u32(crc), u32(data.length), u32(data.length),
      u16(nameBuf.length), u16(0),
      nameBuf, data,
    ]);
    const central = Buffer.concat([
      Buffer.from([0x50, 0x4b, 0x01, 0x02]),
      u16(20), u16(20), u16(0), u16(0), u16(0), u16(0),
      u32(crc), u32(data.length), u32(data.length),
      u16(nameBuf.length), u16(0), u16(0), u16(0), u16(0),
      u32(0), u32(offset),
      nameBuf,
    ]);
    locals.push(local);
    centrals.push(central);
    offset += local.length;
  }
  const body = Buffer.concat(locals);
  const dir = Buffer.concat(centrals);
  const end = Buffer.concat([
    Buffer.from([0x50, 0x4b, 0x05, 0x06]),
    u16(0), u16(0), u16(names.length), u16(names.length),
    u32(dir.length), u32(body.length), u16(0),
  ]);
  return Buffer.concat([body, dir, end]);
}

export async function zipConversationDraft(userId, conversationId) {
  const res = await query(
    `SELECT draft_files FROM w4h.ai_conversations WHERE id = $1::uuid AND user_id = $2`,
    [conversationId, userId]
  );
  if (!res.rowCount) return null;
  const files = res.rows[0].draft_files || {};
  if (!Object.keys(files).length) return Buffer.from([]);
  return zipDraftFiles(files);
}
