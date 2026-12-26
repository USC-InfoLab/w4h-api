CREATE SCHEMA IF NOT EXISTS w4h;

-- Enable pgcrypto extension for gen_random_uuid()
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- ---------------------------------------------------------------------------
-- Users — platform roles: super_admin · project_user. Team admin is NOT a platform role: it is
-- team_members.role = 'team_admin' per team (ADR-004, R-09). The constraint below still accepts
-- legacy values (team_admin / admin / researcher / clinician) so older rows load; the migration
-- after team_members retires global team_admin.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS w4h.users (
  id SERIAL PRIMARY KEY,
  name VARCHAR(255) NOT NULL,
  email VARCHAR(255) UNIQUE NOT NULL,
  password VARCHAR(255) NOT NULL,
  role VARCHAR(50) NOT NULL CHECK (role IN (
    'super_admin', 'team_admin', 'project_user',
    'admin', 'researcher', 'clinician'
  )),
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_users_email ON w4h.users(email);

ALTER TABLE w4h.users ADD COLUMN IF NOT EXISTS api_key_hash text;
ALTER TABLE w4h.users ADD COLUMN IF NOT EXISTS api_key_prefix text;
ALTER TABLE w4h.users ADD COLUMN IF NOT EXISTS api_key_created_at timestamp with time zone;
ALTER TABLE w4h.users ADD COLUMN IF NOT EXISTS api_key_last_used_at timestamp with time zone;
-- Encrypted copy for password step-up reveal (hash remains auth source of truth).
ALTER TABLE w4h.users ADD COLUMN IF NOT EXISTS api_key_encrypted text;
CREATE UNIQUE INDEX IF NOT EXISTS idx_users_api_key_hash ON w4h.users(api_key_hash) WHERE api_key_hash IS NOT NULL;

-- User lifecycle: invited → active → discontinued (ADR-010)
ALTER TABLE w4h.users ADD COLUMN IF NOT EXISTS status text NOT NULL DEFAULT 'active';
ALTER TABLE w4h.users DROP CONSTRAINT IF EXISTS users_status_check;
ALTER TABLE w4h.users ADD CONSTRAINT users_status_check
  CHECK (status IN ('invited', 'active', 'discontinued'));
ALTER TABLE w4h.users ALTER COLUMN password DROP NOT NULL;

-- Per-user UI preferences (e.g. last_project_id). Whitelisted keys only, see routes/users.js.
ALTER TABLE w4h.users ADD COLUMN IF NOT EXISTS preferences jsonb NOT NULL DEFAULT '{}'::jsonb;

-- ---------------------------------------------------------------------------
-- Invitations — time-limited tokens for password set / account activation (U-14)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS w4h.invitations (
  id          SERIAL PRIMARY KEY,
  user_id     INTEGER NOT NULL REFERENCES w4h.users(id) ON DELETE CASCADE,
  token_hash  TEXT NOT NULL UNIQUE,
  invited_by  INTEGER REFERENCES w4h.users(id) ON DELETE SET NULL,
  expires_at  TIMESTAMPTZ NOT NULL,
  used_at     TIMESTAMPTZ,
  revoked_at  TIMESTAMPTZ,
  created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_invitations_user_id ON w4h.invitations(user_id);
CREATE INDEX IF NOT EXISTS idx_invitations_expires_at ON w4h.invitations(expires_at);

-- ---------------------------------------------------------------------------
-- Projects — research workspaces/projects containing members, datasets, and documentation
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS w4h.projects (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  slug text UNIQUE NOT NULL, -- URL-friendly short name (e.g. 'cardio-study')
  name text NOT NULL, -- Descriptive human-readable project name
  description text, -- Summary of the project goals and scope
  status text NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'archived')), -- Status flag (active/archived)
  visibility text NOT NULL DEFAULT 'org-private' CHECK (visibility IN ('org-private', 'project-private', 'internal')), -- Accessibility scope
  irb_protocol_id text, -- Institutional Review Board protocol tracking number
  irb_expiry_date date, -- IRB approval expiration date
  created_by integer NOT NULL REFERENCES w4h.users(id) ON DELETE RESTRICT, -- User who created the project
  created_at timestamp without time zone NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at timestamp without time zone NOT NULL DEFAULT CURRENT_TIMESTAMP
);

ALTER TABLE w4h.projects ADD COLUMN IF NOT EXISTS launchers jsonb NOT NULL DEFAULT '{}'::jsonb;

CREATE INDEX IF NOT EXISTS idx_projects_slug ON w4h.projects(slug);
CREATE INDEX IF NOT EXISTS idx_projects_created_by ON w4h.projects(created_by);

-- ---------------------------------------------------------------------------
-- Datasets — references to structured/unstructured dataset resources
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS w4h.datasets (
  id text COLLATE pg_catalog."default" NOT NULL,
  project_id text COLLATE pg_catalog."default", -- Legacy optional reference to project text ID
  name text COLLATE pg_catalog."default",
  description text COLLATE pg_catalog."default",
  CONSTRAINT datasets_pkey1 PRIMARY KEY (id)
);

CREATE INDEX IF NOT EXISTS idx_datasets_project_id ON w4h.datasets(project_id);

ALTER TABLE IF EXISTS w4h.datasets ADD COLUMN IF NOT EXISTS project_id text COLLATE pg_catalog."default";
ALTER TABLE IF EXISTS w4h.datasets DROP COLUMN IF EXISTS hidden;

-- Registered signal tables for a catalog dataset (platform SoT for table metadata + GeoMTS role mapping; see ADR-003 / ADR-008)
CREATE TABLE IF NOT EXISTS w4h.tables (
  dataset_id text NOT NULL REFERENCES w4h.datasets(id) ON DELETE CASCADE,
  name text NOT NULL,
  source_name text,
  source_url text,
  PRIMARY KEY (dataset_id, name)
);

CREATE INDEX IF NOT EXISTS idx_tables_dataset_id ON w4h.tables(dataset_id);

ALTER TABLE IF EXISTS w4h.tables DROP COLUMN IF EXISTS metabase_url;
ALTER TABLE IF EXISTS w4h.tables ADD COLUMN IF NOT EXISTS mapping_json jsonb;
ALTER TABLE IF EXISTS w4h.tables ADD COLUMN IF NOT EXISTS physical_schema text;
ALTER TABLE IF EXISTS w4h.tables ADD COLUMN IF NOT EXISTS physical_table text;
ALTER TABLE IF EXISTS w4h.tables ADD COLUMN IF NOT EXISTS description text;

-- ---------------------------------------------------------------------------
-- User Projects (Legacy compatibility mapping)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS w4h.user_projects (
  user_id integer NOT NULL,
  project_id uuid NOT NULL, -- References UUID-based projects.id
  CONSTRAINT user_projects_pkey PRIMARY KEY (user_id, project_id),
  CONSTRAINT user_projects_user_fk FOREIGN KEY (user_id) REFERENCES w4h.users (id) ON DELETE CASCADE,
  CONSTRAINT user_projects_fk FOREIGN KEY (project_id) REFERENCES w4h.projects (id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_user_projects_user_id ON w4h.user_projects(user_id);
CREATE INDEX IF NOT EXISTS idx_user_projects_project_id ON w4h.user_projects(project_id);

-- ---------------------------------------------------------------------------
-- Login codes — short-lived email OTP for passwordless sign-in (SMTP required)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS w4h.login_codes (
  id          SERIAL PRIMARY KEY,
  user_id     INTEGER NOT NULL REFERENCES w4h.users(id) ON DELETE CASCADE,
  code_hash   TEXT NOT NULL,
  expires_at  TIMESTAMPTZ NOT NULL,
  attempts    INTEGER NOT NULL DEFAULT 0,
  used_at     TIMESTAMPTZ,
  created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_login_codes_user_id ON w4h.login_codes(user_id);
CREATE INDEX IF NOT EXISTS idx_login_codes_expires_at ON w4h.login_codes(expires_at);

-- ---------------------------------------------------------------------------
-- Docs — documentation pages and knowledgebase articles
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS w4h.docs (
  id uuid NOT NULL DEFAULT gen_random_uuid (),
  slug text COLLATE pg_catalog."default" NOT NULL,
  title text COLLATE pg_catalog."default",
  card_title text COLLATE pg_catalog."default",
  description text COLLATE pg_catalog."default",
  action_label text COLLATE pg_catalog."default",
  doc_type text COLLATE pg_catalog."default",
  sort_order integer DEFAULT 0,
  hidden boolean DEFAULT false,
  updated_at timestamp without time zone,
  is_feature_card boolean DEFAULT false,
  show_in_docs boolean DEFAULT true,
  md text COLLATE pg_catalog."default",
  html text COLLATE pg_catalog."default",
  toc jsonb,
  card_order integer DEFAULT 0,
  CONSTRAINT docs_pkey PRIMARY KEY (id),
  CONSTRAINT docs_slug_key UNIQUE (slug)
);

-- Track who last updated each doc (email of in-app editor, or git author on import)
ALTER TABLE w4h.docs ADD COLUMN IF NOT EXISTS updated_by text COLLATE pg_catalog."default";

CREATE INDEX IF NOT EXISTS idx_docs_slug ON w4h.docs(slug);

-- ---------------------------------------------------------------------------
-- Doc Types — sidebar groupings and doc-type picker options
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS w4h.doc_types (
  slug text PRIMARY KEY,
  label text NOT NULL,
  sort_order integer NOT NULL DEFAULT 0
);

-- ---------------------------------------------------------------------------
-- Project Members — user roles and permissions within specific projects
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS w4h.project_members (
  project_id uuid NOT NULL REFERENCES w4h.projects(id) ON DELETE CASCADE,
  user_id integer NOT NULL REFERENCES w4h.users(id) ON DELETE CASCADE,
  role text NOT NULL CHECK (role IN ('owner', 'editor', 'viewer')), -- Member access role (owner, editor, viewer)
  invited_by integer REFERENCES w4h.users(id) ON DELETE SET NULL, -- User who invited this member
  joined_at timestamp without time zone NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (project_id, user_id)
);

CREATE INDEX IF NOT EXISTS idx_project_members_user_id ON w4h.project_members(user_id);
CREATE INDEX IF NOT EXISTS idx_project_members_project_id ON w4h.project_members(project_id);

-- ---------------------------------------------------------------------------
-- Project Datasets — many-to-many link between projects and associated datasets
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS w4h.project_datasets (
  project_id uuid NOT NULL REFERENCES w4h.projects(id) ON DELETE CASCADE,
  dataset_id text NOT NULL REFERENCES w4h.datasets(id) ON DELETE RESTRICT,
  access_type text NOT NULL DEFAULT 'read' CHECK (access_type IN ('read', 'read_write')), -- Access level on the dataset
  approved_by integer REFERENCES w4h.users(id) ON DELETE SET NULL, -- User who approved linking the dataset
  approved_at timestamp without time zone NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (project_id, dataset_id)
);

CREATE INDEX IF NOT EXISTS idx_project_datasets_dataset_id ON w4h.project_datasets(dataset_id);

-- ---------------------------------------------------------------------------
-- Project notebooks — removed (ADR-018). Analysis lives in git + project pages.
-- ---------------------------------------------------------------------------
DROP TABLE IF EXISTS w4h.project_notebooks;

-- ---------------------------------------------------------------------------
-- Contributions — curated catalog of notebooks, CLI, scripts, postgres extensions
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS w4h.contributions (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  slug text UNIQUE NOT NULL,
  publisher text NOT NULL,
  title text NOT NULL,
  summary text,
  kind text NOT NULL CHECK (kind IN ('notebook', 'cli', 'script', 'postgres_extension', 'dataset', 'sql')),
  kinds text[] NOT NULL DEFAULT ARRAY[]::text[],
  language text NOT NULL DEFAULT 'other' CHECK (language IN ('python', 'r', 'sql', 'csv', 'json', 'other')),
  repo_url text NOT NULL,
  repo_ref text NOT NULL DEFAULT 'main',
  docs_path text NOT NULL DEFAULT 'README.md',
  status text NOT NULL DEFAULT 'published' CHECK (status IN ('draft', 'published', 'deprecated')),
  created_by integer REFERENCES w4h.users(id) ON DELETE SET NULL,
  created_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Sample data packages (manifest.yaml + CSV/JSON, no code) are their own
-- kind — not 'script' (see ADR-016 naming: w4h-sample-<vendor>-<format>).
ALTER TABLE w4h.contributions DROP CONSTRAINT IF EXISTS contributions_kind_check;
ALTER TABLE w4h.contributions ADD CONSTRAINT contributions_kind_check
  CHECK (kind IN ('notebook', 'cli', 'script', 'postgres_extension', 'dataset', 'sql'));
ALTER TABLE w4h.contributions DROP CONSTRAINT IF EXISTS contributions_language_check;
ALTER TABLE w4h.contributions ADD CONSTRAINT contributions_language_check
  CHECK (language IN ('python', 'r', 'sql', 'csv', 'json', 'other'));

ALTER TABLE w4h.contributions ADD COLUMN IF NOT EXISTS kinds text[];
UPDATE w4h.contributions
   SET kinds = ARRAY[kind]::text[]
 WHERE kinds IS NULL OR cardinality(kinds) = 0;
ALTER TABLE w4h.contributions ALTER COLUMN kinds SET DEFAULT ARRAY[]::text[];
ALTER TABLE w4h.contributions ALTER COLUMN kinds SET NOT NULL;

CREATE INDEX IF NOT EXISTS idx_contributions_status ON w4h.contributions(status);
CREATE INDEX IF NOT EXISTS idx_contributions_kind ON w4h.contributions(kind);
CREATE INDEX IF NOT EXISTS idx_contributions_kinds ON w4h.contributions USING GIN (kinds);

-- Super admin curated: which catalog rows may be triggered via the in-app
-- "Run" button (ADR-022). Defaults to false — most contributions are docs-only.
ALTER TABLE w4h.contributions ADD COLUMN IF NOT EXISTS runnable boolean NOT NULL DEFAULT false;

-- Catalog pin (ADR-018): display semver plus last-seen GitHub release/tag.
-- repo_ref remains the git pin the runner checks out. Super admin promotes
-- latest_* onto repo_ref/version after an explicit Update — never auto-follow main.
ALTER TABLE w4h.contributions ADD COLUMN IF NOT EXISTS version text;
ALTER TABLE w4h.contributions ADD COLUMN IF NOT EXISTS latest_version text;
ALTER TABLE w4h.contributions ADD COLUMN IF NOT EXISTS latest_repo_ref text;
ALTER TABLE w4h.contributions ADD COLUMN IF NOT EXISTS version_checked_at timestamptz;

DELETE FROM w4h.contributions WHERE lower(slug) = 'w4h-load-csv';

INSERT INTO w4h.contributions (slug, publisher, title, summary, kind, kinds, language, repo_url, repo_ref, docs_path, status)
VALUES
  (
    'fft-approximate',
    'usc-infolab',
    'fft_approximate',
    'PostgreSQL extension for approximate aggregate range queries on time series (FFT top-k). Install on your database; W4H does not vendor it.',
    'postgres_extension',
    ARRAY['postgres_extension']::text[],
    'sql',
    'https://github.com/USC-InfoLab/fft_approximate',
    'main',
    'README.md',
    'published'
  ),
  (
    'w4h-sample-fitbit-csv',
    'usc-infolab',
    'Fitbit CSV sample',
    'Synthetic Fitbit CSV files and vendor manifest (column types, GeoMTS hints). Pair with the Fitbit CSV importer contribution.',
    'dataset',
    ARRAY['dataset']::text[],
    'csv',
    'https://github.com/USC-InfoLab/w4h-sample-fitbit-csv',
    'main',
    'README.md',
    'published'
  ),
  (
    'w4h-sample-fitbit-csv-importer',
    'usc-infolab',
    'Fitbit CSV importer',
    'Adapt the notebook to ingest Fitbit CSV via the API. The same repo includes a CLI (`import` and `sync`) for cron and incremental updates.',
    'notebook',
    ARRAY['notebook', 'cli']::text[],
    'python',
    'https://github.com/USC-InfoLab/w4h-sample-fitbit-csv-importer',
    'main',
    'README.md',
    'published'
  ),
  (
    'w4h-load-json',
    'usc-infolab',
    'Load sample JSON',
    'Adapt the notebook to load sample JSON into a W4H dataset via the ingest API (GeoMTS mapping, personal API key).',
    'notebook',
    ARRAY['notebook']::text[],
    'python',
    'https://github.com/USC-InfoLab/w4h-load-json',
    'main',
    'README.md',
    'published'
  ),
  (
    'w4h-sample-icde-demo-csv',
    'usc-infolab',
    'ICDE demo CSV sample',
    'Synthetic multi-signal + GPS CSV export (ICDE 2024 demo) with a raw gps_track signal for exercising the geo branch of GeoMTS mapping. Pair with the ICDE demo CSV importer contribution.',
    'dataset',
    ARRAY['dataset']::text[],
    'csv',
    'https://github.com/USC-InfoLab/w4h-sample-icde-demo-csv',
    'main',
    'README.md',
    'published'
  ),
  (
    'w4h-sample-icde-demo-csv-importer',
    'usc-infolab',
    'ICDE demo CSV importer',
    'Adapt the notebook to ingest the ICDE demo CSV sample via the API, including its gps_track geo signal. The same repo includes a CLI (`import` and `sync`) for cron and incremental updates.',
    'notebook',
    ARRAY['notebook', 'cli']::text[],
    'python',
    'https://github.com/USC-InfoLab/w4h-sample-icde-demo-csv-importer',
    'main',
    'README.md',
    'published'
  ),
  (
    'w4h-fitbit-csv-file-importer',
    'usc-infolab',
    'Fitbit — CSV export',
    'Import user-supplied Fitbit CSV files. Notebook has a file chooser; in-app Select importer… drops your export (or the tiny test fixtures when no files are chosen). The large w4h-sample-fitbit-csv package is a separate Contributions listing for demos.',
    'notebook',
    ARRAY['notebook', 'cli']::text[],
    'python',
    'https://github.com/USC-InfoLab/w4h-fitbit-csv-file-importer',
    'main',
    'README.md',
    'published'
  ),
  (
    'w4h-glucose-monitor-csv-file-importer',
    'usc-infolab',
    'Glucose monitor — Dexcom Clarity or LibreLink CSV',
    'Import user-supplied Dexcom Clarity and FreeStyle LibreLink CSV exports via the API. Notebook file chooser; in-app Run uses synthetic fixtures from the repo (Kaggle column layouts cited in README, not bundled).',
    'notebook',
    ARRAY['notebook', 'cli']::text[],
    'python',
    'https://github.com/USC-InfoLab/w4h-glucose-monitor-csv-file-importer',
    'main',
    'README.md',
    'published'
  ),
  (
    'w4h-data-recorder-csv-file-importer',
    'usc-infolab',
    'Empatica E4 — E4 Connect or research CSVs (device discontinued 2025)',
    'Import user-supplied Empatica E4 exports: E4 Connect (headerless unix t0 + Hz), per-signal and merged research CSVs (nurse-stress, GalaxyPPG, pain-prediction). Notebook file chooser; in-app Run uses synthetic fixtures.',
    'notebook',
    ARRAY['notebook', 'cli']::text[],
    'python',
    'https://github.com/USC-InfoLab/w4h-data-recorder-csv-file-importer',
    'main',
    'README.md',
    'published'
  ),
  (
    'w4h-embraceplus-csv-file-importer',
    'usc-infolab',
    'Empatica EmbracePlus — Empatica Cloud download',
    'Import Empatica EmbracePlus Cloud per-minute biomarker CSVs (aggregated_per_minute under participant_data). Not E4 Connect and not Avro raw. Notebook file chooser; in-app Run uses synthetic Cloud-tree fixtures.',
    'notebook',
    ARRAY['notebook', 'cli']::text[],
    'python',
    'https://github.com/USC-InfoLab/w4h-embraceplus-csv-file-importer',
    'main',
    'README.md',
    'published'
  ),
  (
    'w4h-compute-mets',
    'usc-infolab',
    'Compute METs',
    'Derive MET time series from ingested calories + weight (ICDE demo formula, interval-scaled). Notebook + CLI; optional write-back as mets_computed.',
    'notebook',
    ARRAY['notebook', 'cli']::text[],
    'python',
    'https://github.com/USC-InfoLab/w4h-compute-mets',
    'main',
    'README.md',
    'published'
  ),
  (
    'w4h-sql-compute-mets',
    'usc-infolab',
    'Compute METs (SQL)',
    'YAML-bound SQL job: derive mets_computed from mapped calories + weight via the API (ADR-023). Notebook + CLI pick one dataset in a project and call the bind/execute + signals APIs. Distinct from the pandas w4h-compute-mets package.',
    'sql',
    ARRAY['sql', 'notebook', 'cli']::text[],
    'sql',
    'https://github.com/USC-InfoLab/w4h-sql-compute-mets',
    'main',
    'README.md',
    'published'
  ),
  (
    'w4h-fitbit-wear-compliance',
    'usc-infolab',
    'Fitbit wear compliance',
    'Per-subject band wear-time protocol reports (heart rate as the wear proxy, daily windows and thresholds). Notebook + CLI (`report` / `sync`). The Analytics tab''s cohort wear tile is computed by the platform from the same protocol.',
    'notebook',
    ARRAY['notebook', 'cli']::text[],
    'python',
    'https://github.com/USC-InfoLab/w4h-fitbit-wear-compliance',
    'feature/wp2-cli',
    'README.md',
    'published'
  ),
  (
    'w4h-demo-approximate-queries',
    'usc-infolab',
    'Approximate range queries demo',
    'Notebook demo of the fft_approximate PostgreSQL extension: approximate range-aggregate queries compared with exact ones. Install the extension on your own database first (not part of w4h-docker).',
    'notebook',
    ARRAY['notebook']::text[],
    'python',
    'https://github.com/USC-InfoLab/w4h-demo-approximate-queries',
    'master',
    'README.md',
    'published'
  ),
  (
    'w4h-hr-anomaly',
    'usc-infolab',
    'Resting heart-rate anomaly detector',
    'Example model contribution (MVP M4): per-subject resting heart-rate baseline with a robust z-score and an Isolation Forest. Works on any dataset with a mapped heart_rate signal; reads the series API and writes a derived hr_anomaly table. Notebook + CLI. Research/demo only, not a diagnostic.',
    'notebook',
    ARRAY['notebook', 'cli']::text[],
    'python',
    'https://github.com/USC-InfoLab/w4h-hr-anomaly',
    'main',
    'README.md',
    'published'
  )
ON CONFLICT (slug) DO UPDATE SET
  publisher = EXCLUDED.publisher,
  title = EXCLUDED.title,
  summary = EXCLUDED.summary,
  kind = EXCLUDED.kind,
  kinds = EXCLUDED.kinds,
  language = EXCLUDED.language,
  repo_url = EXCLUDED.repo_url,
  docs_path = EXCLUDED.docs_path,
  status = EXCLUDED.status,
  updated_at = NOW();
-- repo_ref, version, latest_version, latest_repo_ref, version_checked_at are
-- Super-admin pins / check cache — do not reset them to seed `main` on boot.

-- First-party contributions vetted for in-app execution (ADR-022 importers, ADR-023 SQL jobs).
UPDATE w4h.contributions SET runnable = true
WHERE slug IN (
  'w4h-sample-fitbit-csv-importer',
  'w4h-sample-icde-demo-csv-importer',
  'w4h-fitbit-csv-file-importer',
  'w4h-glucose-monitor-csv-file-importer',
  'w4h-data-recorder-csv-file-importer',
  'w4h-embraceplus-csv-file-importer',
  'w4h-sql-compute-mets'
);

-- ---------------------------------------------------------------------------
-- Contribution runs — one row per in-app Run trigger (ADR-022 run.sh or ADR-023
-- SQL in-process). Authorization for writes is enforced by downstream ACL checks.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS w4h.contribution_runs (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  contribution_slug text NOT NULL REFERENCES w4h.contributions(slug) ON DELETE CASCADE,
  dataset_id text NOT NULL REFERENCES w4h.datasets(id) ON DELETE CASCADE,
  started_by integer REFERENCES w4h.users(id) ON DELETE SET NULL,
  status text NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'running', 'succeeded', 'failed')),
  started_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
  finished_at timestamptz,
  exit_code integer,
  log text NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_contribution_runs_dataset_id ON w4h.contribution_runs(dataset_id);

-- Latest `@@PROGRESS@@ {...}` line parsed from the script's stdout (see
-- contribution-runner.js), e.g. {signal, signal_index, signal_count, rows_done,
-- rows_total, inserted, skipped}. Null until the script emits one. Added after
-- contribution_runs already existed in some dev databases, so this is an ALTER
-- (CREATE TABLE IF NOT EXISTS above is a no-op against an existing table).
ALTER TABLE w4h.contribution_runs ADD COLUMN IF NOT EXISTS progress jsonb;

-- Pin that was current when the run started (survives a later catalog bump).
ALTER TABLE w4h.contribution_runs ADD COLUMN IF NOT EXISTS version text;
ALTER TABLE w4h.contribution_runs ADD COLUMN IF NOT EXISTS repo_ref text;

-- ---------------------------------------------------------------------------
-- Project Pages — private project documentation (MVP Doc-08). Not platform Help.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS w4h.project_pages (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  project_id uuid NOT NULL REFERENCES w4h.projects(id) ON DELETE CASCADE,
  slug text NOT NULL,
  title text NOT NULL,
  doc_type text NOT NULL DEFAULT 'guide',
  sort_order integer NOT NULL DEFAULT 0,
  md text NOT NULL DEFAULT '',
  html text NOT NULL DEFAULT '',
  toc jsonb NOT NULL DEFAULT '[]'::jsonb,
  created_by integer REFERENCES w4h.users(id) ON DELETE SET NULL,
  updated_by text,
  created_at timestamp without time zone NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at timestamp without time zone NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE (project_id, slug)
);

CREATE INDEX IF NOT EXISTS idx_project_pages_project_id
  ON w4h.project_pages(project_id, sort_order, title);

-- ADR-030: 'html' pages are written in the rich-text editor (html is the source,
-- md is a derived export copy); 'md' pages are older Markdown-sourced rows.
ALTER TABLE w4h.project_pages ADD COLUMN IF NOT EXISTS body_format text NOT NULL DEFAULT 'md';

-- ---------------------------------------------------------------------------
-- Project Docs — LEGACY link of platform Help slugs to projects (Doc-16: retire)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS w4h.project_docs (
  project_id uuid NOT NULL REFERENCES w4h.projects(id) ON DELETE CASCADE,
  doc_slug text NOT NULL REFERENCES w4h.docs(slug) ON DELETE CASCADE, -- References w4h.docs slug
  linked_by integer REFERENCES w4h.users(id) ON DELETE SET NULL,
  linked_at timestamp without time zone NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (project_id, doc_slug)
);

-- ---------------------------------------------------------------------------
-- Project ACL Rules — granular resource access control list configurations
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS w4h.project_acl_rules (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  project_id uuid NOT NULL REFERENCES w4h.projects(id) ON DELETE CASCADE,
  subject_type text NOT NULL CHECK (subject_type IN ('role', 'user')), -- Target of rule (role or specific user)
  subject_key text NOT NULL, -- Role name (e.g. 'researcher') or user ID
  resource_type text NOT NULL CHECK (resource_type IN ('project', 'dataset', 'doc', 'derived_table')), -- Target resource category
  resource_key text, -- Specific resource ID/slug, or NULL to apply to all of resource_type
  permission text NOT NULL CHECK (permission IN ('view', 'edit', 'manage_members', 'link_dataset', 'create_derived')), -- Action permitted/denied
  effect text NOT NULL DEFAULT 'allow' CHECK (effect IN ('allow', 'deny')), -- Rule effect (allow or deny)
  created_by integer REFERENCES w4h.users(id) ON DELETE SET NULL,
  created_at timestamp without time zone NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_project_acl_project_id ON w4h.project_acl_rules(project_id);
CREATE INDEX IF NOT EXISTS idx_project_acl_subject ON w4h.project_acl_rules(subject_type, subject_key);

-- ADR-018: drop notebook ACL (existing DBs keep old CHECK until rewritten)
DELETE FROM w4h.project_acl_rules
 WHERE resource_type = 'notebook' OR permission = 'launch_notebook';
ALTER TABLE w4h.project_acl_rules DROP CONSTRAINT IF EXISTS project_acl_rules_resource_type_check;
ALTER TABLE w4h.project_acl_rules ADD CONSTRAINT project_acl_rules_resource_type_check
  CHECK (resource_type IN ('project', 'dataset', 'doc', 'derived_table'));
ALTER TABLE w4h.project_acl_rules DROP CONSTRAINT IF EXISTS project_acl_rules_permission_check;
ALTER TABLE w4h.project_acl_rules ADD CONSTRAINT project_acl_rules_permission_check
  CHECK (permission IN ('view', 'edit', 'manage_members', 'link_dataset', 'create_derived'));

-- ---------------------------------------------------------------------------
-- Project DB Tokens — tokens for direct programmatic database queries
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS w4h.project_db_tokens (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  project_id uuid NOT NULL REFERENCES w4h.projects(id) ON DELETE CASCADE,
  user_id integer NOT NULL REFERENCES w4h.users(id) ON DELETE CASCADE,
  token_hash text NOT NULL UNIQUE, -- Cryptographic hash of the database access token
  expires_at timestamp without time zone NOT NULL, -- Expiration date and time
  issued_at timestamp without time zone NOT NULL DEFAULT CURRENT_TIMESTAMP,
  revoked_at timestamp without time zone -- Cancellation date and time if manually revoked
);

CREATE INDEX IF NOT EXISTS idx_project_db_tokens_lookup ON w4h.project_db_tokens(project_id, user_id, expires_at);

-- ---------------------------------------------------------------------------
-- Project Organizations — external institutions or partners associated with a project
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS w4h.project_organizations (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  project_id uuid NOT NULL REFERENCES w4h.projects(id) ON DELETE CASCADE,
  short text, -- Short name/abbreviation (e.g. 'NIH')
  name text NOT NULL, -- Full name of organization (e.g. 'National Institutes of Health')
  website_url text, -- Web URL for the organization
  sort_order integer NOT NULL DEFAULT 0,
  created_at timestamp without time zone NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_project_organizations_project_id ON w4h.project_organizations(project_id, sort_order, name);

-- ---------------------------------------------------------------------------
-- HIPAA Audit Log — append-only record of all access and mutations to PHI.
-- Required by HIPAA Security Rule §164.312(b). Never delete rows; retain 6 years.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS w4h.audit_log (
  id          BIGSERIAL PRIMARY KEY,
  timestamp   TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT now(),
  user_id     INTEGER REFERENCES w4h.users(id) ON DELETE SET NULL,
  action      VARCHAR(100) NOT NULL,  -- e.g. 'subject.view', 'data.export', 'user.login'
  resource_type VARCHAR(100),         -- e.g. 'subject', 'dataset', 'user'
  resource_id   TEXT,                 -- id of the affected record
  ip_address    INET,
  user_agent    TEXT,
  details       JSONB                 -- any additional context
);

CREATE INDEX IF NOT EXISTS idx_audit_log_timestamp   ON w4h.audit_log(timestamp);
CREATE INDEX IF NOT EXISTS idx_audit_log_user_id     ON w4h.audit_log(user_id);
CREATE INDEX IF NOT EXISTS idx_audit_log_action      ON w4h.audit_log(action);
CREATE INDEX IF NOT EXISTS idx_audit_log_resource    ON w4h.audit_log(resource_type, resource_id);

-- Append-only, enforced by the database rather than by convention (ADR-010): any UPDATE,
-- DELETE or TRUNCATE fails, whoever runs it. Users are discontinued, never deleted, so the
-- user_id ON DELETE SET NULL above never has to rewrite an entry; a user with audit history
-- cannot be hard-deleted. Dropping the whole database (seed-docs resets w4h-sample) still works.
CREATE OR REPLACE FUNCTION w4h.audit_log_append_only() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  RAISE EXCEPTION 'w4h.audit_log is append-only: % is not allowed (ADR-010)', TG_OP
    USING ERRCODE = 'insufficient_privilege';
END;
$$;

DROP TRIGGER IF EXISTS audit_log_no_update_delete ON w4h.audit_log;
CREATE TRIGGER audit_log_no_update_delete
  BEFORE UPDATE OR DELETE ON w4h.audit_log
  FOR EACH ROW EXECUTE FUNCTION w4h.audit_log_append_only();

DROP TRIGGER IF EXISTS audit_log_no_truncate ON w4h.audit_log;
CREATE TRIGGER audit_log_no_truncate
  BEFORE TRUNCATE ON w4h.audit_log
  FOR EACH STATEMENT EXECUTE FUNCTION w4h.audit_log_append_only();

-- ---------------------------------------------------------------------------
-- Usage Events — feature usage and efficiency metrics.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS w4h.usage_events (
  id          BIGSERIAL PRIMARY KEY,
  timestamp   TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT now(),
  user_id     INTEGER REFERENCES w4h.users(id) ON DELETE SET NULL,
  session_id  TEXT,                   -- client-generated session UUID
  event_type  VARCHAR(100) NOT NULL,  -- e.g. 'dataset.import', 'query.run', 'page.view'
  duration_ms INTEGER,                -- time taken for the action, if measurable
  metadata    JSONB                   -- e.g. { dataset_id, row_count, page, error }
);

CREATE INDEX IF NOT EXISTS idx_usage_events_timestamp  ON w4h.usage_events(timestamp);
CREATE INDEX IF NOT EXISTS idx_usage_events_user_id    ON w4h.usage_events(user_id);
CREATE INDEX IF NOT EXISTS idx_usage_events_event_type ON w4h.usage_events(event_type);
CREATE INDEX IF NOT EXISTS idx_usage_events_session_id ON w4h.usage_events(session_id);

-- ---------------------------------------------------------------------------
-- Survey Responses — periodic questionnaire data for efficiency/ROI reporting.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS w4h.survey_responses (
  id            BIGSERIAL PRIMARY KEY,
  timestamp     TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT now(),
  user_id       INTEGER REFERENCES w4h.users(id) ON DELETE SET NULL,
  survey_type   VARCHAR(100) NOT NULL,  -- e.g. 'efficiency', 'satisfaction'
  responses     JSONB NOT NULL          -- { question_id: answer, ... }
);

CREATE INDEX IF NOT EXISTS idx_survey_responses_user_id     ON w4h.survey_responses(user_id);
CREATE INDEX IF NOT EXISTS idx_survey_responses_survey_type ON w4h.survey_responses(survey_type);

-- ---------------------------------------------------------------------------
-- Teams — research teams / trials (tenancy boundary)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS w4h.teams (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  slug text UNIQUE NOT NULL,
  name text NOT NULL,
  status text NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'deactivated')),
  created_at timestamp without time zone NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at timestamp without time zone NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_teams_slug ON w4h.teams(slug);
CREATE INDEX IF NOT EXISTS idx_teams_status ON w4h.teams(status);

CREATE TABLE IF NOT EXISTS w4h.team_members (
  team_id uuid NOT NULL REFERENCES w4h.teams(id) ON DELETE CASCADE,
  user_id integer NOT NULL REFERENCES w4h.users(id) ON DELETE CASCADE,
  role text NOT NULL DEFAULT 'member'
    CHECK (role IN ('team_admin', 'member')),
  PRIMARY KEY (team_id, user_id)
);

CREATE INDEX IF NOT EXISTS idx_team_members_user_id ON w4h.team_members(user_id);

-- Per-team roles (ADR-004 / MVP v0.11): backfill + widen existing installs
ALTER TABLE w4h.team_members ADD COLUMN IF NOT EXISTS role text;
UPDATE w4h.team_members tm
SET role = CASE
  WHEN u.role IN ('team_admin', 'admin') THEN 'team_admin'
  ELSE 'member'
END
FROM w4h.users u
WHERE u.id = tm.user_id
  AND (tm.role IS NULL OR tm.role NOT IN ('team_admin', 'member'));
UPDATE w4h.team_members SET role = 'member' WHERE role IS NULL;
ALTER TABLE w4h.team_members ALTER COLUMN role SET DEFAULT 'member';
ALTER TABLE w4h.team_members ALTER COLUMN role SET NOT NULL;
ALTER TABLE w4h.team_members DROP CONSTRAINT IF EXISTS team_members_role_check;
ALTER TABLE w4h.team_members ADD CONSTRAINT team_members_role_check
  CHECK (role IN ('team_admin', 'member'));

-- Retire global users.role = team_admin (R-09): a legacy global Team admin was admin on all of
-- their teams, so carry that onto team_members, then drop the global value. Idempotent — the
-- API no longer writes users.role = 'team_admin'.
UPDATE w4h.team_members tm
SET role = 'team_admin'
FROM w4h.users u
WHERE u.id = tm.user_id AND u.role = 'team_admin' AND tm.role <> 'team_admin';
UPDATE w4h.users SET role = 'project_user' WHERE role = 'team_admin';

-- Projects belong to exactly one owning team (ADR-012)
ALTER TABLE w4h.projects ADD COLUMN IF NOT EXISTS team_id uuid REFERENCES w4h.teams(id) ON DELETE RESTRICT;
CREATE INDEX IF NOT EXISTS idx_projects_team_id ON w4h.projects(team_id);

-- Demonstration project: Super admin seeds RO sample datasets for walkthroughs (ADR-017)
ALTER TABLE w4h.projects ADD COLUMN IF NOT EXISTS is_demonstration boolean NOT NULL DEFAULT false;

-- Platform sample catalogs: Super admin seeds; teams may query but must not re-ingest
ALTER TABLE w4h.datasets ADD COLUMN IF NOT EXISTS read_only boolean NOT NULL DEFAULT false;
ALTER TABLE w4h.datasets ADD COLUMN IF NOT EXISTS origin text;

-- Datasets belong to an owning team (nullable for legacy catalog rows)
ALTER TABLE w4h.datasets ADD COLUMN IF NOT EXISTS team_id uuid REFERENCES w4h.teams(id) ON DELETE SET NULL;
CREATE INDEX IF NOT EXISTS idx_datasets_team_id ON w4h.datasets(team_id);

-- Cached analytical summary for project overview (MVP A-01). Updated after ingest / periodically — not live COUNT(*).
ALTER TABLE w4h.datasets ADD COLUMN IF NOT EXISTS summary jsonb;
ALTER TABLE w4h.datasets ADD COLUMN IF NOT EXISTS summary_updated_at timestamp with time zone;

-- Dataset catalog metadata (D-02)
ALTER TABLE w4h.datasets ADD COLUMN IF NOT EXISTS device_type text;
ALTER TABLE w4h.datasets ADD COLUMN IF NOT EXISTS sampling_rate text;
ALTER TABLE w4h.datasets ADD COLUMN IF NOT EXISTS subject_count integer;
ALTER TABLE w4h.datasets ADD COLUMN IF NOT EXISTS date_start date;
ALTER TABLE w4h.datasets ADD COLUMN IF NOT EXISTS date_end date;
ALTER TABLE w4h.datasets ADD COLUMN IF NOT EXISTS irb_reference text;
ALTER TABLE w4h.datasets ADD COLUMN IF NOT EXISTS created_by integer REFERENCES w4h.users(id) ON DELETE SET NULL;
ALTER TABLE w4h.datasets ADD COLUMN IF NOT EXISTS created_at timestamp without time zone NOT NULL DEFAULT CURRENT_TIMESTAMP;
ALTER TABLE w4h.datasets ADD COLUMN IF NOT EXISTS updated_at timestamp without time zone NOT NULL DEFAULT CURRENT_TIMESTAMP;

-- Discoverable catalog listing (D-23): metadata visible to other teams; share still required to use
ALTER TABLE w4h.datasets ADD COLUMN IF NOT EXISTS discoverable boolean NOT NULL DEFAULT true;
CREATE INDEX IF NOT EXISTS idx_datasets_discoverable ON w4h.datasets (discoverable) WHERE discoverable = true;

-- Dataset lifecycle (ADR-010 / D-32): archive hides from default UI; no hard delete
ALTER TABLE w4h.datasets ADD COLUMN IF NOT EXISTS status text NOT NULL DEFAULT 'active';
ALTER TABLE w4h.datasets DROP CONSTRAINT IF EXISTS datasets_status_check;
ALTER TABLE w4h.datasets ADD CONSTRAINT datasets_status_check
  CHECK (status IN ('active', 'archived'));
CREATE INDEX IF NOT EXISTS idx_datasets_status ON w4h.datasets (status);

-- Cross-team dataset shares (ADR-002 / ADR-012) — push-share registry
CREATE TABLE IF NOT EXISTS w4h.dataset_shares (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  dataset_id text NOT NULL REFERENCES w4h.datasets(id) ON DELETE CASCADE,
  target_team_id uuid NOT NULL REFERENCES w4h.teams(id) ON DELETE CASCADE,
  target_project_id uuid REFERENCES w4h.projects(id) ON DELETE CASCADE,
  access_type text NOT NULL DEFAULT 'read' CHECK (access_type IN ('read', 'read_write')),
  shared_by integer REFERENCES w4h.users(id) ON DELETE SET NULL,
  shared_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT unique_dataset_team_project_share
    UNIQUE (dataset_id, target_team_id, target_project_id)
);

CREATE INDEX IF NOT EXISTS idx_dataset_shares_lookup
  ON w4h.dataset_shares (dataset_id, target_team_id);
CREATE INDEX IF NOT EXISTS idx_dataset_shares_target_team
  ON w4h.dataset_shares (target_team_id);

-- Project membership roles: owner / editor / viewer only (migrate legacy admin → editor)
UPDATE w4h.project_members SET role = 'editor' WHERE role = 'admin';
ALTER TABLE w4h.project_members DROP CONSTRAINT IF EXISTS project_members_role_check;
ALTER TABLE w4h.project_members ADD CONSTRAINT project_members_role_check
  CHECK (role IN ('owner', 'editor', 'viewer'));

-- Widen role check on existing databases (CREATE TABLE IF NOT EXISTS does not alter checks)
ALTER TABLE w4h.users DROP CONSTRAINT IF EXISTS users_role_check;
ALTER TABLE w4h.users ADD CONSTRAINT users_role_check
  CHECK (role IN (
    'super_admin', 'team_admin', 'project_user',
    'admin', 'researcher', 'clinician'
  ));

-- ---------------------------------------------------------------------------
-- PHI-safe AI chat (ADR-014) — platform + per-team keys, quotas, threads
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS w4h.platform_ai_settings (
  id integer PRIMARY KEY DEFAULT 1 CHECK (id = 1),
  enabled boolean NOT NULL DEFAULT true,
  anthropic_api_key_encrypted text,
  anthropic_key_prefix text,
  model text NOT NULL DEFAULT 'claude-haiku-4-5-20251001',
  default_monthly_token_quota integer,
  -- Unused: the PHI filter is always strict (ADR-014, 2026-11-28). Kept so old rows need no migration.
  ai_phi_filter text NOT NULL DEFAULT 'strict'
    CHECK (ai_phi_filter IN ('strict', 'permissive')),
  updated_at timestamptz NOT NULL DEFAULT now(),
  updated_by integer REFERENCES w4h.users(id) ON DELETE SET NULL
);

INSERT INTO w4h.platform_ai_settings (id)
VALUES (1)
ON CONFLICT (id) DO NOTHING;

CREATE TABLE IF NOT EXISTS w4h.team_ai_settings (
  team_id uuid PRIMARY KEY REFERENCES w4h.teams(id) ON DELETE CASCADE,
  enabled boolean NOT NULL DEFAULT true,
  anthropic_api_key_encrypted text,
  anthropic_key_prefix text,
  monthly_token_quota integer,
  -- Unused: the PHI filter is always strict (ADR-014, 2026-11-28). Kept so old rows need no migration.
  ai_phi_filter text NOT NULL DEFAULT 'strict'
    CHECK (ai_phi_filter IN ('strict', 'permissive')),
  updated_at timestamptz NOT NULL DEFAULT now(),
  updated_by integer REFERENCES w4h.users(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS w4h.ai_conversations (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id integer NOT NULL REFERENCES w4h.users(id) ON DELETE CASCADE,
  title text NOT NULL DEFAULT 'Chat 1',
  pinned boolean NOT NULL DEFAULT false,
  title_locked boolean NOT NULL DEFAULT false,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_ai_conversations_user
  ON w4h.ai_conversations (user_id, pinned DESC, updated_at DESC);

ALTER TABLE w4h.ai_conversations ADD COLUMN IF NOT EXISTS draft_files jsonb NOT NULL DEFAULT '{}'::jsonb;

-- Team-private contribution drafts (ADR-037): any catalog kind.
-- Files in Postgres, never auto-catalogued, never execute run.sh.
CREATE TABLE IF NOT EXISTS w4h.team_modules (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  team_id uuid NOT NULL REFERENCES w4h.teams(id) ON DELETE CASCADE,
  slug text NOT NULL,
  title text NOT NULL,
  summary text NOT NULL DEFAULT '',
  kind text NOT NULL DEFAULT 'sql' CHECK (kind IN ('notebook', 'cli', 'script', 'postgres_extension', 'dataset', 'sql', 'ingest', 'import_spec')),
  status text NOT NULL DEFAULT 'draft' CHECK (status IN ('draft', 'ready', 'submitted')),
  files jsonb NOT NULL DEFAULT '{}'::jsonb,
  source_conversation_id uuid REFERENCES w4h.ai_conversations(id) ON DELETE SET NULL,
  created_by integer REFERENCES w4h.users(id) ON DELETE SET NULL,
  updated_by integer REFERENCES w4h.users(id) ON DELETE SET NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (team_id, slug)
);
CREATE INDEX IF NOT EXISTS idx_team_modules_team ON w4h.team_modules (team_id, updated_at DESC);
ALTER TABLE w4h.team_modules DROP CONSTRAINT IF EXISTS team_modules_kind_check;
ALTER TABLE w4h.team_modules ADD CONSTRAINT team_modules_kind_check
  CHECK (kind IN ('notebook', 'cli', 'script', 'postgres_extension', 'dataset', 'sql', 'ingest', 'import_spec'));
-- Device clock time zones (ADR-041 A1): the zone device clocks were set in, for this project,
-- with per-subject exceptions until the study roster (ADR-039) carries device_time_zone.
ALTER TABLE w4h.projects ADD COLUMN IF NOT EXISTS device_time_zone text;
ALTER TABLE w4h.projects ADD COLUMN IF NOT EXISTS subject_device_time_zones jsonb NOT NULL DEFAULT '{}'::jsonb;
-- Share with the W4H community (ADR-037 A1): the public repo a team links, and its submission.
ALTER TABLE w4h.team_modules ADD COLUMN IF NOT EXISTS repo_url text;
ALTER TABLE w4h.team_modules ADD COLUMN IF NOT EXISTS repo_tag text;
ALTER TABLE w4h.team_modules ADD COLUMN IF NOT EXISTS submit_note text;
ALTER TABLE w4h.team_modules ADD COLUMN IF NOT EXISTS submitted_at timestamptz;
ALTER TABLE w4h.team_modules ADD COLUMN IF NOT EXISTS submitted_by integer REFERENCES w4h.users(id) ON DELETE SET NULL;
CREATE INDEX IF NOT EXISTS idx_team_modules_submitted ON w4h.team_modules (submitted_at DESC) WHERE status = 'submitted';

CREATE TABLE IF NOT EXISTS w4h.ai_messages (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  conversation_id uuid NOT NULL REFERENCES w4h.ai_conversations(id) ON DELETE CASCADE,
  role text NOT NULL CHECK (role IN ('user', 'assistant')),
  content text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_ai_messages_conversation
  ON w4h.ai_messages (conversation_id, created_at ASC);
-- Cross-org project collaboration (ADR-027): teams other than the owning team that may
-- contribute members and datasets to one project. 'pending' until a Team admin of the
-- invited team accepts.
CREATE TABLE IF NOT EXISTS w4h.project_teams (
  project_id uuid NOT NULL REFERENCES w4h.projects(id) ON DELETE CASCADE,
  team_id uuid NOT NULL REFERENCES w4h.teams(id) ON DELETE CASCADE,
  status text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'active')),
  invited_by integer REFERENCES w4h.users(id) ON DELETE SET NULL,
  accepted_by integer REFERENCES w4h.users(id) ON DELETE SET NULL,
  created_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
  accepted_at timestamptz,
  PRIMARY KEY (project_id, team_id)
);

CREATE INDEX IF NOT EXISTS idx_project_teams_team_id ON w4h.project_teams(team_id);

-- An approved Admin who has not created their team yet (ADR-028): they may create teams, but
-- have no membership. Set when a Super admin approves an access request; never grants more.
ALTER TABLE w4h.users ADD COLUMN IF NOT EXISTS can_create_teams boolean NOT NULL DEFAULT false;

-- Published notebook reports (ADR-029): an Admin's interactive HTML snapshot, kept per project.
CREATE TABLE IF NOT EXISTS w4h.project_reports (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  project_id uuid NOT NULL REFERENCES w4h.projects(id) ON DELETE CASCADE,
  title text NOT NULL,
  description text,
  html text NOT NULL,
  size_bytes integer NOT NULL,
  sha256 text NOT NULL,
  dataset_ids text[] NOT NULL DEFAULT '{}',
  source jsonb NOT NULL DEFAULT '{}'::jsonb,
  snapshot_at timestamptz NOT NULL DEFAULT now(),
  created_by integer REFERENCES w4h.users(id) ON DELETE SET NULL,
  created_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_project_reports_project
  ON w4h.project_reports (project_id, created_at DESC);

-- Project analyses (ADR-032): what a project added to its Analytics tab. Built-ins
-- (`builtin:*`) are shown by default; a row with hidden = true removes one. Other keys are
-- published catalog slugs (w4h.contributions). No FK to contributions: a row survives a
-- catalog change so an Admin can still see and remove it.
CREATE TABLE IF NOT EXISTS w4h.project_analyses (
  project_id uuid NOT NULL REFERENCES w4h.projects(id) ON DELETE CASCADE,
  analysis_key text NOT NULL,
  hidden boolean NOT NULL DEFAULT false,
  position integer NOT NULL DEFAULT 0,
  settings jsonb NOT NULL DEFAULT '{}'::jsonb,
  added_by integer REFERENCES w4h.users(id) ON DELETE SET NULL,
  added_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (project_id, analysis_key)
);

-- REDCap connections (ADR-033): one per REDCap project linked to a W4H project. The API token
-- is encrypted under TOKEN_SECRET (same helper as API keys) and never returned. `mapping` is the
-- validated field choice; each sync replaces the mapped tables in `dataset_id`.
CREATE TABLE IF NOT EXISTS w4h.redcap_connections (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  project_id uuid NOT NULL REFERENCES w4h.projects(id) ON DELETE CASCADE,
  dataset_id text REFERENCES w4h.datasets(id) ON DELETE SET NULL,
  label text NOT NULL,
  api_url text NOT NULL,
  token_enc text NOT NULL,
  redcap_project_id text,
  redcap_title text,
  redcap_version text,
  is_longitudinal boolean NOT NULL DEFAULT false,
  mapping jsonb,
  last_sync_at timestamptz,
  last_sync_status text CHECK (last_sync_status IN ('succeeded', 'failed')),
  last_sync_detail jsonb,
  created_by integer REFERENCES w4h.users(id) ON DELETE SET NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_redcap_connections_project ON w4h.redcap_connections (project_id);

-- Agent and user SQL queries (ADR-034 §5): what ran as the project's scoped role, for
-- provenance, audit and "save as signal" / "save as draft". Results are not stored.
CREATE TABLE IF NOT EXISTS w4h.agent_queries (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  project_id uuid NOT NULL REFERENCES w4h.projects(id) ON DELETE CASCADE,
  dataset_id text REFERENCES w4h.datasets(id) ON DELETE SET NULL,
  user_id integer REFERENCES w4h.users(id) ON DELETE SET NULL,
  sql text NOT NULL,
  purpose text,
  generated_by text NOT NULL DEFAULT 'ai' CHECK (generated_by IN ('ai', 'user')),
  model text,
  columns jsonb,
  row_count integer,
  duration_ms integer,
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_agent_queries_project ON w4h.agent_queries (project_id, created_at DESC);

-- Signal provenance registry (ADR-035): what each signal in a dataset is and what produced it.
-- One row per (dataset, signal). Measures are one platform-wide list so that "mets" means one
-- thing everywhere; clashes are found by measure, not by table name.
CREATE TABLE IF NOT EXISTS w4h.measures (
  key text PRIMARY KEY CHECK (key ~ '^[a-z][a-z0-9_]{1,40}$'),
  label text NOT NULL,
  unit text,
  description text,
  created_by integer REFERENCES w4h.users(id) ON DELETE SET NULL,
  created_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP
);
INSERT INTO w4h.measures (key, label, unit, description) VALUES
  ('mets', 'Metabolic equivalents (METs)', 'MET', 'Energy expenditure relative to rest, per subject over time.'),
  ('wear_compliance', 'Wear compliance', '%', 'Share of time or days a device was worn, by a stated protocol.'),
  ('hr_anomaly', 'Heart-rate anomaly score', NULL, 'Per-sample or per-window deviation from a subject''s heart-rate baseline.'),
  ('heart_rate', 'Heart rate', 'bpm', 'Beats per minute.'),
  ('resting_heart_rate', 'Resting heart rate', 'bpm', 'Heart rate at rest, usually per day.'),
  ('steps', 'Steps', 'steps', 'Step count.'),
  ('calories', 'Energy expenditure', 'kcal', 'Calories burned.'),
  ('sleep_duration', 'Sleep duration', 'min', 'Minutes asleep per period.')
ON CONFLICT (key) DO NOTHING;

-- Which measures a catalog contribution computes (reviewed methods); Super admin curated.
ALTER TABLE w4h.contributions ADD COLUMN IF NOT EXISTS measures text[] NOT NULL DEFAULT ARRAY[]::text[];
UPDATE w4h.contributions SET measures = ARRAY['mets']
 WHERE slug IN ('w4h-sql-compute-mets', 'w4h-compute-mets') AND cardinality(measures) = 0;
UPDATE w4h.contributions SET measures = ARRAY['wear_compliance']
 WHERE slug = 'w4h-fitbit-wear-compliance' AND cardinality(measures) = 0;
UPDATE w4h.contributions SET measures = ARRAY['hr_anomaly']
 WHERE slug = 'w4h-hr-anomaly' AND cardinality(measures) = 0;

CREATE TABLE IF NOT EXISTS w4h.signal_provenance (
  dataset_id text NOT NULL,
  signal text NOT NULL,
  -- import: file/API ingest · redcap · contribution: catalog method run · query: saved query (person or AI)
  producer_kind text NOT NULL CHECK (producer_kind IN ('import', 'redcap', 'contribution', 'query')),
  producer jsonb NOT NULL DEFAULT '{}'::jsonb,       -- slug + version | query_id + sql | source_name
  measure_key text REFERENCES w4h.measures(key) ON DELETE SET NULL ON UPDATE CASCADE,
  sources jsonb NOT NULL DEFAULT '[]'::jsonb,       -- source tables read
  generated_by text CHECK (generated_by IN ('user', 'ai')),
  project_id uuid REFERENCES w4h.projects(id) ON DELETE SET NULL,  -- project it was made in
  -- project: only the project it was made in · dataset: every project linked to the dataset
  visibility text NOT NULL DEFAULT 'dataset' CHECK (visibility IN ('project', 'dataset')),
  -- source: imported data · unreviewed / validated: a saved query · reviewed: a catalog method
  review_status text NOT NULL DEFAULT 'source' CHECK (review_status IN ('source', 'unreviewed', 'validated', 'reviewed')),
  validation_note text,
  validated_by integer REFERENCES w4h.users(id) ON DELETE SET NULL,
  validated_at timestamptz,
  shared_by integer REFERENCES w4h.users(id) ON DELETE SET NULL,
  shared_at timestamptz,
  created_by integer REFERENCES w4h.users(id) ON DELETE SET NULL,
  created_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (dataset_id, signal)
);
CREATE INDEX IF NOT EXISTS idx_signal_provenance_measure ON w4h.signal_provenance (measure_key);
CREATE INDEX IF NOT EXISTS idx_signal_provenance_project ON w4h.signal_provenance (project_id) WHERE visibility = 'project';

-- Backfill (idempotent): signals registered before the registry. Saved queries keep their
-- project and stay project-only; everything else is dataset-wide as before.
INSERT INTO w4h.signal_provenance (dataset_id, signal, producer_kind, producer, sources, generated_by, project_id, visibility, review_status, created_by)
SELECT t.dataset_id, t.name,
       CASE
         WHEN t.mapping_json::jsonb ? 'derived' THEN 'query'
         WHEN c.slug IS NOT NULL THEN 'contribution'
         WHEN t.source_name = 'REDCap' THEN 'redcap'
         ELSE 'import'
       END,
       CASE
         WHEN t.mapping_json::jsonb ? 'derived' THEN jsonb_build_object('query_id', t.mapping_json::jsonb->'derived'->>'query_id', 'sql', t.mapping_json::jsonb->'derived'->>'sql')
         WHEN c.slug IS NOT NULL THEN jsonb_build_object('slug', c.slug, 'version', c.version)
         ELSE jsonb_build_object('source_name', t.source_name)
       END,
       COALESCE(t.mapping_json::jsonb->'derived'->'sources', '[]'::jsonb),
       t.mapping_json::jsonb->'derived'->>'generated_by',
       CASE WHEN t.mapping_json::jsonb ? 'derived' AND (t.mapping_json::jsonb->'derived'->>'project_id') ~ '^[0-9a-f-]{36}$'
            THEN (t.mapping_json::jsonb->'derived'->>'project_id')::uuid END,
       CASE WHEN t.mapping_json::jsonb ? 'derived' THEN 'project' ELSE 'dataset' END,
       CASE WHEN t.mapping_json::jsonb ? 'derived' THEN 'unreviewed' WHEN c.slug IS NOT NULL THEN 'reviewed' ELSE 'source' END,
       NULL
  FROM w4h.tables t
  LEFT JOIN w4h.contributions c ON c.slug = t.source_name
 WHERE t.dataset_id IS NOT NULL AND t.name IS NOT NULL
ON CONFLICT (dataset_id, signal) DO NOTHING;
UPDATE w4h.signal_provenance p SET measure_key = c.measures[1]
  FROM w4h.contributions c
 WHERE p.producer_kind = 'contribution' AND p.measure_key IS NULL
   AND c.slug = p.producer->>'slug' AND cardinality(c.measures) > 0;

-- Platform access requests (ADR-028): a prospective PI with a verified USC email asks for a
-- Team admin account + initial team. Not an account until a Super admin fulfills it.
CREATE TABLE IF NOT EXISTS w4h.access_requests (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  name text NOT NULL,
  email text NOT NULL,
  affiliation text,
  purpose text,
  status text NOT NULL DEFAULT 'unverified'
    CHECK (status IN ('unverified', 'pending', 'fulfilled', 'declined', 'spam')),
  verify_token_hash text,
  verify_expires_at timestamptz,
  verified_at timestamptz,
  created_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
  handled_by integer REFERENCES w4h.users(id) ON DELETE SET NULL,
  handled_at timestamptz,
  note text,
  user_id integer REFERENCES w4h.users(id) ON DELETE SET NULL
);

-- One open (unverified or pending) request per email.
CREATE UNIQUE INDEX IF NOT EXISTS uniq_access_requests_open_email
  ON w4h.access_requests (lower(email))
  WHERE status IN ('unverified', 'pending');
CREATE INDEX IF NOT EXISTS idx_access_requests_status
  ON w4h.access_requests (status, created_at DESC);

-- ---------------------------------------------------------------------------
-- Pilot installs (ADR-031): install facts and timed test sessions
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS w4h.install_settings (
  key text PRIMARY KEY,
  value text NOT NULL
);

-- task_key comes from a fixed server-side list (lib/test-sessions.js), never free text.
CREATE TABLE IF NOT EXISTS w4h.test_sessions (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id integer REFERENCES w4h.users(id) ON DELETE SET NULL,
  task_key text NOT NULL,
  started_at timestamptz NOT NULL DEFAULT now(),
  ended_at timestamptz,
  end_reason text CHECK (end_reason IN ('completed', 'abandoned', 'timed_out'))
);
CREATE UNIQUE INDEX IF NOT EXISTS uq_test_sessions_open
  ON w4h.test_sessions (user_id) WHERE ended_at IS NULL;
CREATE INDEX IF NOT EXISTS idx_test_sessions_started ON w4h.test_sessions (started_at);

-- ---------------------------------------------------------------------------
-- Labs (ADR-036): a lab holds one or more teams and is run by its Admins.
-- lab_members is the source of truth for Admin; team_members.role = 'team_admin' is kept as a
-- copy on every team of the lab (lib/labs.js syncLabAdmins) so team-scoped checks stay valid.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS w4h.labs (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  slug text UNIQUE NOT NULL,
  name text NOT NULL,
  wordmark text CHECK (wordmark IS NULL OR char_length(wordmark) <= 24),
  status text NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'deactivated')),
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now()
);
-- ADR-036 §8: self-service deactivate (any lab) or hard-delete (only once it has zero teams,
-- enforced below by teams.lab_id ... ON DELETE RESTRICT, not just by application logic).
ALTER TABLE w4h.labs ADD COLUMN IF NOT EXISTS status text NOT NULL DEFAULT 'active'
  CHECK (status IN ('active', 'deactivated'));
CREATE INDEX IF NOT EXISTS idx_labs_status ON w4h.labs (status);

CREATE TABLE IF NOT EXISTS w4h.lab_members (
  lab_id uuid NOT NULL REFERENCES w4h.labs(id) ON DELETE CASCADE,
  user_id integer NOT NULL REFERENCES w4h.users(id) ON DELETE CASCADE,
  role text NOT NULL DEFAULT 'admin' CHECK (role IN ('admin')),
  created_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (lab_id, user_id)
);
CREATE INDEX IF NOT EXISTS idx_lab_members_user ON w4h.lab_members (user_id);

ALTER TABLE w4h.teams ADD COLUMN IF NOT EXISTS lab_id uuid REFERENCES w4h.labs(id) ON DELETE RESTRICT;
CREATE INDEX IF NOT EXISTS idx_teams_lab_id ON w4h.teams (lab_id);

-- Logo bytes live in the database so backups carry them (ADR-031). PNG, JPEG or WebP only.
CREATE TABLE IF NOT EXISTS w4h.lab_branding (
  lab_id uuid PRIMARY KEY REFERENCES w4h.labs(id) ON DELETE CASCADE,
  logo bytea NOT NULL,
  logo_mime text NOT NULL CHECK (logo_mime IN ('image/png', 'image/jpeg', 'image/webp')),
  updated_at timestamptz NOT NULL DEFAULT now(),
  updated_by integer REFERENCES w4h.users(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS w4h.lab_ai_settings (
  lab_id uuid PRIMARY KEY REFERENCES w4h.labs(id) ON DELETE CASCADE,
  enabled boolean NOT NULL DEFAULT true,
  anthropic_api_key_encrypted text,
  anthropic_key_prefix text,
  monthly_token_quota integer,
  updated_at timestamptz NOT NULL DEFAULT now(),
  updated_by integer REFERENCES w4h.users(id) ON DELETE SET NULL
);

-- Backfill: every team without a lab becomes its own lab (same id, name and slug).
INSERT INTO w4h.labs (id, slug, name)
SELECT t.id,
       CASE WHEN EXISTS (SELECT 1 FROM w4h.labs l WHERE l.slug = t.slug)
            THEN t.slug || '-' || left(t.id::text, 8) ELSE t.slug END,
       t.name
FROM w4h.teams t
WHERE t.lab_id IS NULL
ON CONFLICT (id) DO NOTHING;
UPDATE w4h.teams t SET lab_id = t.id
WHERE t.lab_id IS NULL AND EXISTS (SELECT 1 FROM w4h.labs l WHERE l.id = t.id);

-- Whoever is team_admin on a team is an Admin of its lab; then every lab Admin is team_admin on
-- every team of the lab. Both idempotent.
INSERT INTO w4h.lab_members (lab_id, user_id, role)
SELECT DISTINCT t.lab_id, tm.user_id, 'admin'
FROM w4h.team_members tm
JOIN w4h.teams t ON t.id = tm.team_id
WHERE tm.role = 'team_admin' AND t.lab_id IS NOT NULL
ON CONFLICT (lab_id, user_id) DO NOTHING;

-- ADR-036: teams that share the same Admins are one lab. The 1:1 backfill above is only a
-- bootstrap; merge backfill labs (lab.id = a team id) that have the identical admin set.
-- A later "New lab" has a fresh uuid and is left alone.
DO $$
DECLARE
  rec RECORD;
BEGIN
  FOR rec IN
    WITH backfill AS (
      SELECT l.id FROM w4h.labs l
      WHERE EXISTS (SELECT 1 FROM w4h.teams t WHERE t.id = l.id)
    ),
    admin_sets AS (
      SELECT lm.lab_id,
             coalesce(string_agg(lm.user_id::text, ',' ORDER BY lm.user_id), '') AS admins
      FROM w4h.lab_members lm
      JOIN backfill b ON b.id = lm.lab_id
      GROUP BY lm.lab_id
    ),
    ranked AS (
      SELECT a.lab_id, a.admins,
             row_number() OVER (
               PARTITION BY a.admins
               ORDER BY (br.lab_id IS NOT NULL) DESC, l.created_at ASC, l.id ASC
             ) AS rn
      FROM admin_sets a
      JOIN w4h.labs l ON l.id = a.lab_id
      LEFT JOIN w4h.lab_branding br ON br.lab_id = l.id
      WHERE a.admins <> ''
    )
    SELECT r.lab_id AS drop_id, k.lab_id AS keep_id
    FROM ranked r
    JOIN ranked k ON k.admins = r.admins AND k.rn = 1
    WHERE r.rn > 1
  LOOP
    UPDATE w4h.teams SET lab_id = rec.keep_id, updated_at = CURRENT_TIMESTAMP
     WHERE lab_id = rec.drop_id;
    INSERT INTO w4h.lab_members (lab_id, user_id, role)
    SELECT rec.keep_id, user_id, role FROM w4h.lab_members WHERE lab_id = rec.drop_id
    ON CONFLICT (lab_id, user_id) DO NOTHING;
    INSERT INTO w4h.lab_branding (lab_id, logo, logo_mime, updated_at, updated_by)
    SELECT rec.keep_id, logo, logo_mime, updated_at, updated_by
    FROM w4h.lab_branding WHERE lab_id = rec.drop_id
    ON CONFLICT (lab_id) DO NOTHING;
    INSERT INTO w4h.lab_ai_settings (lab_id, enabled, anthropic_api_key_encrypted, anthropic_key_prefix,
                                     monthly_token_quota, updated_at, updated_by)
    SELECT rec.keep_id, enabled, anthropic_api_key_encrypted, anthropic_key_prefix,
           monthly_token_quota, updated_at, updated_by
    FROM w4h.lab_ai_settings WHERE lab_id = rec.drop_id
    ON CONFLICT (lab_id) DO NOTHING;
    DELETE FROM w4h.labs WHERE id = rec.drop_id;
  END LOOP;
END $$;

INSERT INTO w4h.team_members (team_id, user_id, role)
SELECT t.id, lm.user_id, 'team_admin'
FROM w4h.lab_members lm
JOIN w4h.teams t ON t.lab_id = lm.lab_id
ON CONFLICT (team_id, user_id) DO UPDATE SET role = 'team_admin';

-- AI settings move from team to lab; the first team in the lab with a key wins.
INSERT INTO w4h.lab_ai_settings (lab_id, enabled, anthropic_api_key_encrypted, anthropic_key_prefix,
                                 monthly_token_quota, updated_at, updated_by)
SELECT DISTINCT ON (t.lab_id) t.lab_id, s.enabled, s.anthropic_api_key_encrypted, s.anthropic_key_prefix,
       s.monthly_token_quota, s.updated_at, s.updated_by
FROM w4h.team_ai_settings s
JOIN w4h.teams t ON t.id = s.team_id
WHERE t.lab_id IS NOT NULL
ORDER BY t.lab_id, (s.anthropic_api_key_encrypted IS NULL), s.updated_at DESC
ON CONFLICT (lab_id) DO NOTHING;
