/**
 * Server-owned activPAL Events importer scaffold for AI-22 chat drafts.
 * W4H never executes these files. The person zips them and runs locally.
 */
import { query } from '../../db.js';
import { publicFiles } from './module-draft.js';

const MAX_FILES = 24;
const MAX_TOTAL_BYTES = 400_000;

function parseHeaderLine(raw, delimiter) {
  const line = String(raw || '').replace(/^\uFEFF/, '').split(/\r?\n/, 1)[0] || '';
  if (!line.trim()) throw new Error('Paste the Events header line only (column names), not data rows.');
  if (/\n/.test(String(raw || '')) && String(raw).split(/\n/).length > 2) {
    throw new Error('Send column names only. Do not paste Events rows into chat.');
  }
  const delim = delimiter === ';' || delimiter === 'semicolon' ? ';'
    : delimiter === '\t' || delimiter === 'tab' ? '\t'
      : ',';
  const headers = line.split(delim).map((h) => h.trim().replace(/^"|"$/g, '')).filter(Boolean);
  if (headers.length < 2) throw new Error('That does not look like an Events header. Include Time and ActivityCode.');
  const canon = (h) => String(h).toLowerCase().replace(/[^a-z0-9]+/g, '');
  const have = new Set(headers.map(canon));
  if (!have.has('time')) throw new Error('The header needs a Time column (PAL Excel serial).');
  if (![...have].some((h) => h === 'activitycode' || h === 'activity')) {
    throw new Error('The header needs ActivityCode (0 sedentary, 1 standing, 2 stepping, plus your custom codes).');
  }
  return { delim, headers };
}

function yamlQuote(s) {
  return JSON.stringify(String(s));
}

function buildFiles({ headers, delim, title, extraCodes }) {
  const headerCsv = headers.join(',');
  const delimName = delim === ';' ? 'semicolon' : delim === '\t' ? 'tab' : 'comma';
  const slug = 'activpal-events-custom';
  const extra = String(extraCodes || '').trim().slice(0, 400);
  const contribution = `# Custom activPAL Events importer (PALAnalysis / PALbatch).
# Only your team sees it until you share it from its team page. W4H never runs this.

slug: ${slug}
kind: ingest
publisher: team

inputs:
  - key: dataset_id
    type: dataset
    create: empty
  - key: files
    type: files
    required: false
    summary: activPAL Events CSV from PALAnalysis or PALbatch (your export).
    keywords: [activpal, palanalysis, palbatch, pal]
    detect_headers:
      - ${headerCsv}

table_prefix: activpal
`;

  const palEvents = `device: activPAL
export: PALAnalysis / PALbatch Events
delimiter: ${delimName}
excel_serial_time: true
excel_epoch: 1899-12-30
time_column: Time
activity_code_column: ActivityCode
activity_codes:
  0: sedentary
  1: standing
  2: stepping
custom_codes_kept: true
${extra ? `notes: ${yamlQuote(extra)}\n` : ''}headers:
${headers.map((h) => `  - ${yamlQuote(h)}`).join('\n')}
subject_id: parent folder name, else file stem
`;

  const readme = `# ${title}

Custom **activPAL Events** importer for this team.

- Time is an Excel serial (local). Convert it before ingest.
- ActivityCode 0 / 1 / 2 plus whatever your PAL software added — keep custom codes as-is.
- Delimiter: ${delimName}.
- Tables use prefix \`activpal\`.
- No notebook. Run the CLI locally with your API key. W4H will not execute \`run.sh\`.

## Import

\`\`\`bash
cp .env.example .env   # W4H_API_KEY
python3 import_activpal.py --dataset-id <id> --data-dir /path/to/events
\`\`\`

Put each person's file in a folder named for that wearer, or the file name becomes \`subject_id\`.

Only your team sees it. To share it with other labs, open it under Contributions → Your team and follow Share with the W4H community.
`;

  const envExample = `W4H_API_KEY=
W4H_API_BASE=http://localhost:2026
`;

  const runSh = `#!/bin/sh
set -e
cd "$(dirname "$0")"
exec python3 import_activpal.py "$@"
`;

  const py = `#!/usr/bin/env python3
"""activPAL Events CSV → W4H csv-batch. Team-custom headers. Never commit API keys."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

TABLE_PREFIX = "activpal"
CHUNK = 500
EPOCH = datetime(1899, 12, 30)
PROGRESS = "@@PROGRESS@@"


def load_env():
    p = Path(__file__).resolve().parent / ".env"
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def api_key():
    k = os.environ.get("W4H_API_KEY", "").strip()
    if not k:
        raise SystemExit("Set W4H_API_KEY in .env")
    return k


def api_base():
    return os.environ.get("W4H_API_BASE", "http://localhost:2026").rstrip("/")


def canon(h):
    return "".join(c for c in str(h).lower() if c.isalnum())


def is_events_header(headers):
    c = {canon(h) for h in headers}
    return "time" in c and ("activitycode" in c or "activity" in c)


def skip_to_header(reader):
    first = None
    for _ in range(20):
        row = next(reader, None)
        if row is None:
            return first or []
        headers = [h.strip() for h in row]
        if first is None:
            first = headers
        if is_events_header(headers):
            return headers
        nonempty = [h for h in headers if h]
        if len(nonempty) >= 3 and not is_events_header(headers):
            return headers
    return first or []


def excel_serial_to_iso(raw):
    s = str(raw or "").strip()
    if not s:
        return ""
    try:
        days = float(s)
    except ValueError:
        return s
    if days < 20000 or days > 80000:
        return s
    return (EPOCH + timedelta(days=days)).isoformat(sep=" ", timespec="seconds")


def detect_delim(path):
    text = Path(path).read_text(encoding="utf-8-sig")
    for line in text.splitlines()[:20]:
        for d in [",", ";", chr(9)]:
            parts = [p.strip() for p in line.split(d)]
            if is_events_header(parts):
                return d
    return ${JSON.stringify(delim)}


def subject_id(path):
    parent = path.parent.name.strip()
    skip = {".", "..", "csv", "data", "events", "export", "exports"}
    if parent and parent.lower() not in skip:
        return parent
    return path.stem


def post_json(url, body, key):
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as e:
        raise SystemExit(f"API {e.code}: {e.read().decode('utf-8', 'replace')[:800]}") from e


def mapping(headers):
    c = [canon(h) for h in headers]
    time_i = c.index("time") if "time" in c else 0
    code_i = next((i for i, x in enumerate(c) if x in ("activitycode", "activity")), None)
    columns = []
    for h in headers:
        name = canon(h) or "col"
        if name == "time":
            columns.append({"name": "time", "source": h, "type": "timestamp", "role": "time"})
        elif name in ("activitycode", "activity"):
            columns.append({"name": "activity_code", "source": h, "type": "integer", "role": "value"})
        elif name in ("subjectid", "subject"):
            columns.append({"name": "subject_id", "source": h, "type": "text", "role": "subject"})
        else:
            columns.append({"name": name[:60], "source": h, "type": "text", "role": "value"})
    if not any(col["name"] == "subject_id" for col in columns):
        columns.append({"name": "subject_id", "type": "text", "role": "subject", "injected": True})
    return columns, headers[time_i] if time_i is not None else "Time"


def iter_chunks(path, delim, columns, sid):
    time_name = next((c["name"] for c in columns if c.get("role") == "time"), "time")
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f, delimiter=delim)
        headers = skip_to_header(reader)
        raw_index = {h: i for i, h in enumerate(headers)}
        chunk = []
        for cells in reader:
            if not cells or not any(str(x).strip() for x in cells):
                continue
            row = {}
            for col in columns:
                if col.get("injected"):
                    continue
                src = col.get("source") or col["name"]
                i = raw_index.get(src)
                row[col["name"]] = cells[i] if i is not None and i < len(cells) else ""
            if time_name in row:
                row[time_name] = excel_serial_to_iso(row[time_name])
            if not str(row.get("subject_id") or "").strip():
                row["subject_id"] = sid
            if not str(row.get(time_name) or "").strip():
                continue
            chunk.append(row)
            if len(chunk) >= CHUNK:
                yield chunk
                chunk = []
        if chunk:
            yield chunk


def import_file(path, dataset_id, key, base):
    delim = detect_delim(path)
    with path.open(newline="", encoding="utf-8-sig") as f:
        headers = skip_to_header(csv.reader(f, delimiter=delim))
    if not is_events_header(headers):
        print(f"skip (not Events): {path}", file=sys.stderr)
        return 0
    columns, _ = mapping(headers)
    sid = subject_id(path)
    n = 0
    url = f"{base}/datasets/{dataset_id}/import/csv-batch"
    for i, rows in enumerate(iter_chunks(path, delim, columns, sid), start=1):
        payload = {
            "table_prefix": TABLE_PREFIX,
            "signal": "events",
            "mode": "append" if i > 1 else "replace" if n == 0 else "append",
            "columns": columns,
            "rows": rows,
        }
        if i == 1:
            payload["mode"] = "replace"
        post_json(url, payload, key)
        n += len(rows)
        print(f"{PROGRESS} {json.dumps({'file': path.name, 'rows': n})}", flush=True)
    return n


def collect_csvs(data_dir):
    root = Path(data_dir)
    return sorted(p for p in root.rglob("*.csv") if p.is_file() and "_w4h_" not in p.parts)


def main():
    load_env()
    p = argparse.ArgumentParser(description="Import activPAL Events CSVs into W4H")
    p.add_argument("--dataset-id", default=os.environ.get("W4H_DATASET_ID", ""))
    p.add_argument("--data-dir", required=True)
    args = p.parse_args()
    if not args.dataset_id:
        raise SystemExit("Pass --dataset-id")
    files = collect_csvs(args.data_dir)
    if not files:
        raise SystemExit("No CSV files found")
    key = api_key()
    base = api_base()
    total = 0
    for path in files:
        total += import_file(path, args.dataset_id, key, base)
    print(f"imported {total} rows from {len(files)} files")


if __name__ == "__main__":
    main()
`;

  return {
    'contribution.yaml': contribution,
    'pal_events.yaml': palEvents,
    'README.md': readme,
    '.env.example': envExample,
    'run.sh': runSh,
    'import_activpal.py': py,
  };
}

export async function startActivpalImporter(ctx, input) {
  const id = String(ctx.conversationId || '').trim();
  if (!id) throw new Error('This chat has no conversation yet.');
  const { delim, headers } = parseHeaderLine(input.header_line || input.headers, input.delimiter);
  const title = String(input.title || 'activPAL Events (custom)').trim().slice(0, 80);
  const filesNew = buildFiles({
    headers,
    delim,
    title,
    extraCodes: input.extra_activity_codes,
  });
  const res = await query(
    `SELECT id, draft_files FROM w4h.ai_conversations WHERE id = $1::uuid AND user_id = $2`,
    [id, ctx.user.id]
  );
  if (!res.rowCount) throw new Error('Conversation not found.');
  const prev = res.rows[0].draft_files && typeof res.rows[0].draft_files === 'object'
    ? res.rows[0].draft_files
    : {};
  const next = { ...prev, ...filesNew };
  const names = Object.keys(next);
  if (names.length > MAX_FILES) throw new Error(`A prototype can have at most ${MAX_FILES} files.`);
  const total = names.reduce((n, p) => n + Buffer.byteLength(String(next[p] || ''), 'utf8'), 0);
  if (total > MAX_TOTAL_BYTES) throw new Error('Prototype is too large.');
  await query(
    `UPDATE w4h.ai_conversations SET draft_files = $2::jsonb, updated_at = NOW() WHERE id = $1::uuid`,
    [id, JSON.stringify(next)]
  );
  const list = publicFiles(next);
  return {
    model: {
      title,
      headers,
      delimiter: delim === ';' ? 'semicolon' : delim === '\t' ? 'tab' : 'comma',
      files: list,
      note: 'Prototype activPAL importer in this chat. W4H will not run it. A team Admin can save it to the team; sharing is from the team page.',
    },
    ui: { kind: 'module_draft', files: list, written: 'contribution.yaml' },
    summary: `Started activPAL importer (${headers.length} columns)`,
  };
}
