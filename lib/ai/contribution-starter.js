/**
 * Skeleton files for an AI-drafted contribution of any catalog kind.
 * W4H never executes these files.
 */
import { query } from '../../db.js';
import { publicFiles } from './module-draft.js';
import { normalizeModuleKind } from '../team-modules.js';

const MAX_FILES = 40;
const MAX_TOTAL_BYTES = 400_000;

function slugify(title) {
  return String(title || 'team-module')
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 48) || 'team-module';
}

function contributionYaml({ slug, kind, title, summary, withTests = false }) {
  const base = `# Team-private draft. Super admin still catalogs a GitHub repo. W4H never runs this.

slug: ${slug}
kind: ${kind}
publisher: team
title: ${JSON.stringify(title)}
summary: ${JSON.stringify(summary || '')}
`;
  if (!withTests) return base;
  return `${base}
tests:
  automated:
    command: pytest tests/ -q
    sample:
      kind: fixtures
      path: tests/fixtures
`;
}

function readme({ title, kind }) {
  return `# ${title}

Team draft · **${kind}**. Not in the public catalog.

Only your team sees it. To share it with other labs, open it under Contributions → Your team and follow Share with the W4H community.
W4H does not run \`run.sh\` from a team module.
`;
}

function filesFor({ kind, slug, title, summary }) {
  const yml = contributionYaml({ slug, kind, title, summary });
  const md = readme({ title, kind });
  if (kind === 'sql') {
    return {
      'manifest.yaml': `kind: sql
sql: sql/compute.sql
requires: []
produces: []
`,
      'sql/compute.sql': `-- YAML-bound SQL job. Bind identifiers from w4h.tables; do not hardcode table names.\nSELECT 1 AS ok;\n`,
      'README.md': md,
    };
  }
  if (kind === 'dataset') {
    return {
      'manifest.yaml': `format: csv
signals: []
`,
      'README.md': md,
    };
  }
  if (kind === 'notebook') {
    return {
      'contribution.yaml': yml,
      'README.md': md,
      'analysis.ipynb': JSON.stringify({
        nbformat: 4,
        nbformat_minor: 5,
        metadata: { kernelspec: { display_name: 'Python 3', language: 'python', name: 'python3' } },
        cells: [
          { cell_type: 'markdown', metadata: {}, source: [`# ${title}\n`, '\n', 'Team draft. Do not paste participant rows here.\n'] },
          { cell_type: 'code', metadata: {}, outputs: [], execution_count: null, source: ['# Use W4H_API_KEY. Do not commit .env.\n'] },
        ],
      }, null, 2),
    };
  }
  if (kind === 'postgres_extension') {
    return {
      'contribution.yaml': yml,
      'README.md': md,
      'sql/extension.sql': `-- Operator installs with CREATE EXTENSION on their Postgres. Not run by w4h-api.\n`,
    };
  }
  // ingest/cli/script: a code package (ADR-022), runnable and testable on the person's own
  // computer — unlike a declarative import spec (ADR-041), which only ever runs in the browser.
  // ADR-041 §"Code package" promises run.sh, tests/ + tests/fixtures/, and a CI workflow; this
  // scaffold writes all of them now instead of the bare contribution.yaml + main.py it used to.
  return {
    'contribution.yaml': contributionYaml({ slug, kind: kind === 'ingest' ? 'cli' : kind, title, summary, withTests: true }),
    'README.md': md,
    'pyproject.toml': `[project]
name = "${slug}"
version = "0.1.0"
description = ${JSON.stringify(title)}
requires-python = ">=3.10"
dependencies = [
  "requests>=2.28",
]

[project.optional-dependencies]
dev = ["pytest>=7.0"]

[tool.pytest.ini_options]
testpaths = ["tests"]
`,
    '.env.example': `# Copy to .env and fill in locally. Never commit .env.
W4H_API_BASE=http://localhost:2026
W4H_API_KEY=
`,
    '.gitignore': `.env
.env.*
!.env.example
__pycache__/
*.pyc
.pytest_cache/
.venv/
`,
    'run.sh': `#!/usr/bin/env bash
# Usage: ./run.sh import   (loads data; needs W4H_API_KEY and W4H_API_BASE)
#        ./run.sh test     (runs tests/ with pytest; no credentials needed)
set -euo pipefail
cd "$(cd "$(dirname "\${BASH_SOURCE[0]}")" && pwd)"

case "\${1:-import}" in
  test)
    python3 -m pytest tests/ -q
    ;;
  import)
    : "\${W4H_API_KEY:?Set W4H_API_KEY (Profile -> API keys) first.}"
    : "\${W4H_API_BASE:=http://localhost:2026}"
    python3 main.py "\${@:2}"
    ;;
  *)
    echo "Usage: $0 {import|test}" >&2
    exit 1
    ;;
esac
`,
    'main.py': `#!/usr/bin/env python3
# Team draft CLI/script. Reads W4H_API_KEY / W4H_API_BASE from the environment. Not run by W4H.
def main():
    raise SystemExit("Fill in this ${kind} contribution.")

if __name__ == "__main__":
    main()
`,
    'tests/test_main.py': `"""Run with ./run.sh test. Add real fixtures under tests/fixtures/ and assert against them —
this placeholder only checks the module imports."""
import importlib


def test_imports():
    importlib.import_module("main")
`,
    'tests/fixtures/.gitkeep': '',
    '.github/workflows/test.yml': `name: test
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install -e ".[dev]"
      - run: ./run.sh test
`,
  };
}

export async function startContribution(ctx, input) {
  const id = String(ctx.conversationId || '').trim();
  if (!id) throw new Error('This chat has no conversation yet.');
  const kind = normalizeModuleKind(input.kind);
  const title = String(input.title || `${kind} module`).trim().slice(0, 80);
  const slug = slugify(input.slug || title);
  const summary = String(input.summary || '').trim().slice(0, 400);
  const filesNew = filesFor({ kind, slug, title, summary });
  const res = await query(
    `SELECT id, draft_files FROM w4h.ai_conversations WHERE id = $1::uuid AND user_id = $2`,
    [id, ctx.user.id]
  );
  if (!res.rowCount) throw new Error('Conversation not found.');
  const prev = res.rows[0].draft_files && typeof res.rows[0].draft_files === 'object'
    ? res.rows[0].draft_files
    : {};
  const next = { ...prev, ...filesNew };
  if (Object.keys(next).length > MAX_FILES) throw new Error(`A prototype can have at most ${MAX_FILES} files.`);
  const total = Object.keys(next).reduce((n, p) => n + Buffer.byteLength(String(next[p] || ''), 'utf8'), 0);
  if (total > MAX_TOTAL_BYTES) throw new Error('Prototype is too large.');
  await query(
    `UPDATE w4h.ai_conversations SET draft_files = $2::jsonb, updated_at = NOW() WHERE id = $1::uuid`,
    [id, JSON.stringify(next)]
  );
  const list = publicFiles(next);
  return {
    model: {
      kind,
      title,
      slug,
      files: list,
      note: 'Prototype in this chat. W4H will not run it. A team Admin can save it to the team; sharing is from the team page.',
    },
    ui: { kind: 'module_draft', files: list, written: Object.keys(filesNew)[0] },
    summary: `Started ${kind} contribution “${title}”`,
  };
}
