/**
 * File-importer dialog copy lives on the `files` input in the sibling
 * repo's contribution.yaml. The Select importer dialog renders that;
 * it does not hard-code device instructions.
 */
import fs from 'fs';
import path from 'path';
import { parse as parseYaml } from 'yaml';

const SIBLING_REPOS_ROOT = process.env.CONTRIBUTION_RUNNER_REPO_ROOT
  || path.resolve(process.cwd(), '..');

const SLUG_RE = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;

function text(value, max) {
  const s = String(value ?? '').replace(/\s+/g, ' ').trim();
  return s ? s.slice(0, max) : '';
}

function httpsUrl(value) {
  const s = String(value ?? '').trim();
  if (!/^https:\/\//i.test(s) || s.length > 500 || /[\s<>]/.test(s)) return '';
  return s;
}

const ACCEPT_RE = /^(csv|txt|tsv|zip|avro)$/;

function acceptList(value) {
  const list = Array.isArray(value) ? value : (value == null || value === '' ? [] : [value]);
  const out = [];
  for (const item of list) {
    const s = String(item || '').trim().toLowerCase().replace(/^\./, '');
    if (ACCEPT_RE.test(s) && !out.includes(s)) out.push(s);
  }
  return out.length ? out : ['csv'];
}
function hints(value) {
  const list = Array.isArray(value) ? value : (value == null || value === '' ? [] : [value]);
  const out = [];
  for (const item of list) {
    const s = String(item || '').trim().replace(/\\/g, '/');
    if (!s || s.length > 80 || s.includes('..') || s.startsWith('/') || /[\0\n]/.test(s)) continue;
    out.push(s);
  }
  return out;
}

// Header sets for detection: each entry is a comma-separated list of column names
// that must all be present ("Id,ActivityDate").
function headerSets(value) {
  const list = Array.isArray(value) ? value : (value == null || value === '' ? [] : [value]);
  const out = [];
  for (const item of list) {
    const cols = String(item || '').split(',').map((c) => c.trim()).filter(Boolean);
    if (!cols.length || cols.length > 20 || cols.some((c) => c.length > 80)) continue;
    out.push(cols.join(','));
    if (out.length >= 50) break;
  }
  return out;
}

// Words in a dataset's name that suggest this importer ("embrace", "e4").
function keywords(value) {
  const list = Array.isArray(value) ? value : (value == null || value === '' ? [] : [value]);
  return list
    .map((k) => String(k || '').trim().toLowerCase())
    .filter((k) => k && k.length <= 40)
    .slice(0, 20);
}

// Files the importer does not load, with a plain reason for the person dropping them:
// [{ match: "*.avro" | "reports/" | "name.csv", label, why }].
function vendorDocs(value, fallbackUrl, fallbackLabel) {
  const out = [];
  const add = (url, label) => {
    const href = httpsUrl(url);
    if (!href || out.some((d) => d.docs_url === href)) return;
    out.push({ docs_url: href, docs_label: text(label, 60) || 'Vendor docs' });
  };
  add(fallbackUrl, fallbackLabel);
  const list = Array.isArray(value) ? value : [];
  for (const item of list) {
    if (!item || typeof item !== 'object') continue;
    add(item.url || item.docs_url, item.label || item.docs_label);
    if (out.length >= 8) break;
  }
  return out;
}

function ignoredFiles(value) {
  const list = Array.isArray(value) ? value : [];
  const out = [];
  for (const item of list) {
    if (!item || typeof item !== 'object') continue;
    const match = hints(item.match);
    const label = text(item.label, 80);
    if (!match.length || !label) continue;
    const row = { match, label, why: text(item.why, 600) };
    const docsUrl = httpsUrl(item.docs_url);
    if (docsUrl) {
      row.docs_url = docsUrl;
      row.docs_label = text(item.docs_label, 60) || 'Vendor docs';
    }
    out.push(row);
    if (out.length >= 20) break;
  }
  return out;
}

function repoDirForSlug(slug) {
  const key = String(slug || '').trim();
  if (!SLUG_RE.test(key)) return null;
  const root = path.resolve(SIBLING_REPOS_ROOT);
  const repo = path.resolve(root, key);
  if (repo !== root && !repo.startsWith(root + path.sep)) return null;
  return repo;
}

function readYamlDoc(yamlPath) {
  if (!fs.existsSync(yamlPath)) return null;
  try {
    return parseYaml(fs.readFileSync(yamlPath, 'utf8'));
  } catch (e) {
    console.warn(`[contribution-inputs] could not read ${yamlPath}: ${e.message}`);
    return null;
  }
}

/** Sibling sample-data slug: contribution.yaml live.sample.repo, else strip `-importer`. */
function pairedSampleSlug(importerSlug, importerDoc) {
  const live = importerDoc?.tests?.live?.sample;
  if (live?.kind === 'sibling' && live?.repo && SLUG_RE.test(String(live.repo))) {
    return String(live.repo);
  }
  const key = String(importerSlug || '');
  if (key.endsWith('-importer')) return key.slice(0, -'-importer'.length);
  return null;
}

/**
 * UI copy for Sample package rows in Select importer… — from the paired
 * sample-data repo's manifest.yaml (title / description / vendor / format).
 * Catalog `summary` on the importer is contributor-facing (notebook/CLI).
 */
export function samplePackageForSlug(slug) {
  const importerRepo = repoDirForSlug(slug);
  if (!importerRepo || !fs.existsSync(importerRepo)) return null;
  const importerDoc = readYamlDoc(path.join(importerRepo, 'contribution.yaml'));
  const sampleSlug = pairedSampleSlug(slug, importerDoc);
  if (!sampleSlug) return null;
  const sampleRepo = repoDirForSlug(sampleSlug);
  if (!sampleRepo || !fs.existsSync(sampleRepo)) return null;
  const manifest = readYamlDoc(path.join(sampleRepo, 'manifest.yaml'));
  if (!manifest || typeof manifest !== 'object') return null;
  const title = text(manifest.title, 120);
  const description = text(manifest.description, 400);
  const vendor = text(manifest.vendor, 40);
  const format = text(manifest.format, 20).toLowerCase();
  if (!title && !description && !vendor) return null;
  return {
    slug: sampleSlug,
    title: title || '',
    description: description || '',
    vendor: vendor || '',
    format: format || '',
  };
}

export function fileInputForSlug(slug) {
  const repo = repoDirForSlug(slug);
  if (!repo) return null;
  const doc = readYamlDoc(path.join(repo, 'contribution.yaml'));
  if (!doc) return null;
  const inputs = Array.isArray(doc?.inputs) ? doc.inputs : [];
  const input = inputs.find((item) => item && item.type === 'files');
  if (!input) return null;
  const docs = vendorDocs(input.docs, input.docs_url, input.docs_label);
  return {
    summary: text(input.summary, 400),
    note: text(input.note, 500),
    docs_url: docs[0]?.docs_url || '',
    docs_label: docs[0]?.docs_label || '',
    docs,
    extra_note: text(input.extra_note, 600),
    drop_label: text(input.drop_label, 120),
    files_button: text(input.files_button, 80),
    folder_button: text(input.folder_button, 80),
    ignored: text(input.ignored, 200),
    ignored_files: ignoredFiles(input.ignored_files),
    // Files loaded only when the person ticks them (large, e.g. raw Avro): same shape as ignored_files.
    optional_files: ignoredFiles(input.optional_files),
    outside_include: text(input.outside_include, 300),
    empty: text(input.empty, 300),
    include: hints(input.include),
    detect: hints(input.detect),
    detect_headers: headerSets(input.detect_headers),
    keywords: keywords(input.keywords),
    accept: acceptList(input.accept),
    options: optionList(doc.options),
  };
}

const OPTION_KEY_RE = /^[a-z][a-z0-9_]{0,39}$/;
const MAX_OPTIONS = 12;

/**
 * Choices a person makes for one import (ADR-022 §Options), from contribution.yaml `options:`.
 * Only booleans for now: { key, type: 'boolean', default, label, help, requires, rows_per_file }.
 * `requires` is an optional_files match ("*.avro"): the choice applies only when those files are
 * included. `rows_per_file` lets the dialog estimate how many rows the choice adds.
 */
function optionList(value) {
  const list = Array.isArray(value) ? value : [];
  const out = [];
  for (const item of list) {
    if (!item || typeof item !== 'object') continue;
    const key = String(item.key || '').trim();
    const label = text(item.label, 120);
    if (!OPTION_KEY_RE.test(key) || !label || out.some((o) => o.key === key)) continue;
    if ((item.type || 'boolean') !== 'boolean') continue;
    const row = { key, type: 'boolean', default: item.default === true, label, help: text(item.help, 500) };
    const requires = hints(item.requires)[0];
    if (requires) row.requires = requires;
    const perFile = Number(item.rows_per_file);
    if (Number.isFinite(perFile) && perFile > 0) row.rows_per_file = Math.round(perFile);
    out.push(row);
    if (out.length >= MAX_OPTIONS) break;
  }
  return out;
}

export function runOptionsForSlug(slug) {
  const repo = repoDirForSlug(slug);
  if (!repo) return [];
  const doc = readYamlDoc(path.join(repo, 'contribution.yaml'));
  return optionList(doc?.options);
}

/**
 * Check a Run request's `options` against the declarations: only declared keys, booleans only.
 * Undeclared choices are refused rather than dropped, so a person never thinks a choice applied.
 * Returns { ok, values } with every declared key filled (defaults for the ones not sent).
 */
export function resolveRunOptions(declared, requested) {
  const values = Object.fromEntries((declared || []).map((o) => [o.key, o.default === true]));
  if (requested == null) return { ok: true, values };
  if (typeof requested !== 'object' || Array.isArray(requested)) {
    return { ok: false, error: 'options must be an object' };
  }
  for (const [key, value] of Object.entries(requested)) {
    if (!(key in values)) return { ok: false, error: `Unknown option for this importer: ${String(key).slice(0, 60)}` };
    if (typeof value !== 'boolean') return { ok: false, error: `Option ${key} must be true or false` };
    values[key] = value;
  }
  return { ok: true, values };
}

/** W4H_OPTION_<KEY>=1|0 for run.sh. */
export function runOptionsEnv(values) {
  return Object.fromEntries(
    Object.entries(values || {}).map(([key, on]) => [`W4H_OPTION_${key.toUpperCase()}`, on ? '1' : '0'])
  );
}

export function acceptsFileUpload(slug) {
  return Boolean(fileInputForSlug(slug));
}
