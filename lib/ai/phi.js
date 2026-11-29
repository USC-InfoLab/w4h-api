/**
 * PHI filter for AI chat (ADR-014). Always on. Two levels:
 *  - clear:   a recognizable identifier. Blocked; nobody can send it.
 *  - unclear: may or may not be PHI. Shown to the user, who edits or confirms.
 */
const CLEAR = [
  ['email', /\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b/gi],
  ['ssn', /\b\d{3}-\d{2}-\d{4}\b/g],
  ['mrn', /\b(?:mrn|medical[\s_-]?record)[:\s#]*(?=[A-Z-]*\d)[A-Z0-9-]{4,}\b/gi],
  ['subject_id', /\b(?:subject|participant|patient)[_\s-]?(?:id|identifier)\s*[:=]\s*[A-Z0-9._-]{2,}\b/gi],
  ['gps', /(?<![\d.])-?\d{1,2}\.\d{4,},\s*-?\d{1,3}\.\d{4,}\b/g],
];
const UNCLEAR = [
  ['mrn_mention', /\b(?:mrn|medical[\s_-]?record)[:\s#]*[A-Z0-9-]{4,}\b/gi],
  ['long_identifier', /\b\d{9,}\b/g],
  ['raw_signal_or_location', /raw (?:row|timeseries|time-series|signal)s?|gps track|\blat(?:itude)?\s*[:=]|\blon(?:gitude)?\s*[:=]/gi],
];
const UUID_RE = /\b[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b/gi;

function find(rules, text, where) {
  return rules.flatMap(([reason, re]) => [...text.matchAll(re)].slice(0, 3).map((m) => ({
    reason, match: m[0].slice(0, 80), where,
  })));
}

/** Any match at either level; for names that are simply dropped when suspicious. */
export function scanPhiText(text) {
  const src = String(text || '');
  const reasons = [...new Set([...find(CLEAR, src), ...find(UNCLEAR, src)].map((f) => f.reason))];
  return { blocked: reasons.length > 0, reasons };
}

/**
 * Remove clear identifiers from an earlier assistant turn before it is replayed. Claude wrote
 * that text (often an example address), so it must not block the rest of the conversation.
 */
export function redactPhi(text) {
  return CLEAR.reduce((t, [reason, re]) => t.replace(re, `[${reason} removed]`), String(text || ''));
}

/**
 * Clear identifiers are looked for in every user turn and file. Unclear ones only in the new
 * question and its files: earlier questions were already reviewed when they were sent.
 */
export function reviewPhi(messages, files = []) {
  const clear = [];
  const unclear = [];
  messages.forEach((m, i) => {
    if (m.role !== 'user') return;
    const isNew = i === messages.length - 1;
    clear.push(...find(CLEAR, m.content, isNew ? 'your message' : 'an earlier message'));
    if (isNew) unclear.push(...find(UNCLEAR, m.content.replace(UUID_RE, ' '), 'your message'));
  });
  for (const f of files) {
    const text = `${f.name}\n${f.text}`;
    clear.push(...find(CLEAR, text, f.name));
    unclear.push(...find(UNCLEAR, text.replace(UUID_RE, ' '), f.name));
  }
  return { clear, unclear };
}
