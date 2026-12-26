# API Index

Structural map of `w4h-api` for agents and humans. **Index only** — not API docs.

- Regenerate: `npm run index:api`
- Generated: 2026-12-19
- Do not hand-edit the lists below; change code, then re-run the script.

## Orientation

| Area | Path |
|------|------|
| Entry | `app.js` |
| Auth | `auth.js` |
| DB helpers | `db.js`, `lib/db-init.js` |
| Routes | `routes/` |
| Lib | `lib/` |
| Schema | `data/schema.sql`, `data/projects_acl.sql` |
| CLI | `bin/w4h` |

## Mounts

| Mount | File |
|-------|------|
| `/users` | `routes/users.js` |
| `/datasets` | `routes/datasets.js` |
| `/docs` | `routes/docs.js` |
| `/config` | `routes/config.js` |
| `/platform` | `routes/platform.js` |
| `/projects` | `routes/projects.js` |
| `/teams` | `routes/team-modules.js` |
| `/teams` | `routes/teams.js` |
| `/labs` | `routes/labs.js` |
| `/contributions` | `routes/contributions.js` |
| `/packages` | `routes/contributions.js` |
| `/ai` | `routes/ai.js` |
| `/access-requests` | `routes/access-requests.js` |

Unmounted route modules: `routes/data.js`, `routes/subjects.js`

## Endpoints (220)

- **Root:** GET `/`
- **`/users`:** POST `/users/login` · POST `/users/send-code` · POST `/users/verify-code` · POST `/users/token-valid` · GET `/users/dev/login-as` · POST `/users/dev/login-as` · GET `/users/invite/:token` · POST `/users/invite/accept` · POST `/users/invite/resend` · POST `/users/invite/revoke` · GET `/users/me/session` · GET `/users/me/preferences` · PATCH `/users/me/preferences` · GET `/users/me/api-key` · POST `/users/me/api-key/reveal` · POST `/users/me/api-key` · DELETE `/users/me/api-key` · DELETE `/users/user/:email/api-key` · GET `/users/` · GET `/users/user/:email` · POST `/users/profile` · POST `/users/add` · POST `/users/set` · POST `/users/discontinue` · POST `/users/resume` · DELETE `/users/:email` · GET `/users/roles`
- **`/datasets`:** GET `/datasets/projects` · GET `/datasets/projects-admin` · GET `/datasets/projects-admin/:id` · POST `/datasets/projects-admin` · PUT `/datasets/projects-admin/:id` · GET `/datasets/tableinfo` · GET `/datasets/` · POST `/datasets/` · GET `/datasets/shares` · GET `/datasets/share-targets` · DELETE `/datasets/shares/:shareId` · GET `/datasets/:id/shares` · POST `/datasets/:id/shares` · DELETE `/datasets/:id` · PATCH `/datasets/:id` · POST `/datasets/:id/import/csv-batch` · POST `/datasets/:id/clear-data` · POST `/datasets/:id/summary/refresh` · POST `/datasets/:id/contributions/:slug/sql` · GET `/datasets/:id/dependents` · GET `/datasets/:id/signals` · GET `/datasets/:id/analytics/cohort` · POST `/datasets/:id/analytics/cohort` · GET `/datasets/:id/analytics/catalog` · POST `/datasets/:id/analytics/series` · GET `/datasets/:id`
- **`/docs`:** GET `/docs/` · GET `/docs/search` · GET `/docs/cards/feature` · GET `/docs/export` · GET `/docs/refresh/preview` · POST `/docs/refresh` · GET `/docs/types` · POST `/docs/types` · GET `/docs/:slug` · PUT `/docs/:slug` · DELETE `/docs/:slug`
- **`/config`:** GET `/config/status` · GET `/config/admin-home` · GET `/config/team-home` · GET `/config/usage` · GET `/config/api-usage` · POST `/config/client-usage` · GET `/config/usage-export` · POST `/config/usage-export/send` · POST `/config/report-issue` · GET `/config/audit-log` · GET `/config/database-settings` · GET `/config/mailer-settings` · POST `/config/mailer-settings` · DELETE `/config/mailer-settings` · POST `/config/mailer-test` · GET `/config/app-settings` · POST `/config/app-settings` · POST `/config/init-database` · POST `/config/admin-setup` · POST `/config/init-builtin` · POST `/config/install-credentials/reveal` · POST `/config/install-credentials/reset-super-admin` · GET `/config/test-sessions` · POST `/config/test-sessions/start` · POST `/config/test-sessions/end` · GET `/config/test` · POST `/config/reset`
- **`/platform`:** GET `/platform/hub-principles`
- **`/projects`:** GET `/projects/` · POST `/projects/` · GET `/projects/collaboration-invites` · GET `/projects/:id/db-tokens` · DELETE `/projects/:id/db-tokens/purge-inactive` · DELETE `/projects/:id/db-tokens/:tokenId` · GET `/projects/:id/acl` · PUT `/projects/:id/acl` · GET `/projects/:id/linkable-datasets` · GET `/projects/:id` · PATCH `/projects/:id` · POST `/projects/:id/members` · PATCH `/projects/:id/members/:userId` · DELETE `/projects/:id/members/:userId` · PUT `/projects/:id/members` · PUT `/projects/:id/organizations` · PUT `/projects/:id/datasets` · POST `/projects/:id/datasets/:datasetId/link` · DELETE `/projects/:id/datasets/:datasetId` · GET `/projects/:id/invitable-teams` · POST `/projects/:id/teams` · POST `/projects/:id/teams/:teamId/accept` · DELETE `/projects/:id/teams/:teamId` · PUT `/projects/:id/docs` · GET `/projects/:id/pages` · POST `/projects/:id/pages` · GET `/projects/:id/pages/:slug` · PUT `/projects/:id/pages/:slug` · DELETE `/projects/:id/pages/:slug` · PATCH `/projects/:id/page-categories` · POST `/projects/:id/db-token` · GET `/projects/:id/reports` · POST `/projects/:id/reports` · GET `/projects/:id/reports/:reportId/content` · DELETE `/projects/:id/reports/:reportId` · GET `/projects/:id/analyses` · POST `/projects/:id/analyses` · GET `/projects/:id/analyses/:key/notebook` · DELETE `/projects/:id/analyses/:key` · GET `/projects/:id/irb-report` · GET `/projects/:id/redcap` · POST `/projects/:id/redcap` · GET `/projects/:id/redcap/:cid/dictionary` · PUT `/projects/:id/redcap/:cid/mapping` · POST `/projects/:id/redcap/:cid/sync` · DELETE `/projects/:id/redcap/:cid` · POST `/projects/:id/queries` · POST `/projects/:id/queries/:qid/save-signal` · POST `/projects/:id/datasets/:datasetId/signals/:signal/validate` · POST `/projects/:id/datasets/:datasetId/signals/:signal/visibility` · POST `/projects/:id/datasets/:datasetId/signals/:signal/measure`
- **`/teams`:** GET `/teams/` · POST `/teams/` · GET `/teams/:id` · PATCH `/teams/:id` · POST `/teams/:id/move` · POST `/teams/:id/members` · PATCH `/teams/:id/members/:userId` · DELETE `/teams/:id/members/:userId`
- **`/labs`:** GET `/labs/` · POST `/labs/` · GET `/labs/:id` · PATCH `/labs/:id` · GET `/labs/:id/logo` · PUT `/labs/:id/logo` · DELETE `/labs/:id/logo` · POST `/labs/:id/admins` · DELETE `/labs/:id/admins/:userId`
- **`/contributions`:** GET `/contributions/` · GET `/contributions/runs/:id` · POST `/contributions/inspect` · POST `/contributions/check-updates` · POST `/contributions/:slug/update-version` · POST `/contributions/:slug/uploads` · GET `/contributions/uploads/:uploadId` · PUT `/contributions/uploads/:uploadId/body` · PUT `/contributions/uploads/:uploadId/files/:name` · DELETE `/contributions/uploads/:uploadId/files/:name` · DELETE `/contributions/uploads/:uploadId` · GET `/contributions/submissions` · GET `/contributions/measures` · POST `/contributions/measures` · GET `/contributions/:slug` · POST `/contributions/` · POST `/contributions/:slug/run` · PATCH `/contributions/:slug` · DELETE `/contributions/:slug`
- **`/packages`:** GET `/packages/` · GET `/packages/runs/:id` · POST `/packages/inspect` · POST `/packages/check-updates` · POST `/packages/:slug/update-version` · POST `/packages/:slug/uploads` · GET `/packages/uploads/:uploadId` · PUT `/packages/uploads/:uploadId/body` · PUT `/packages/uploads/:uploadId/files/:name` · DELETE `/packages/uploads/:uploadId/files/:name` · DELETE `/packages/uploads/:uploadId` · GET `/packages/submissions` · GET `/packages/measures` · POST `/packages/measures` · GET `/packages/:slug` · POST `/packages/` · POST `/packages/:slug/run` · PATCH `/packages/:slug` · DELETE `/packages/:slug`
- **`/ai`:** GET `/ai/status` · GET `/ai/settings/platform` · PATCH `/ai/settings/platform` · GET `/ai/settings/team/:teamId` · PATCH `/ai/settings/team/:teamId` · GET `/ai/settings/lab/:labId` · PATCH `/ai/settings/lab/:labId` · GET `/ai/conversations` · POST `/ai/conversations` · GET `/ai/conversations/:id/draft.zip` · GET `/ai/conversations/:id` · PATCH `/ai/conversations/:id` · DELETE `/ai/conversations/:id` · POST `/ai/chat`
- **`/access-requests`:** POST `/access-requests/` · POST `/access-requests/verify` · GET `/access-requests/count` · GET `/access-requests/` · POST `/access-requests/:id/fulfill` · POST `/access-requests/:id/decline` · POST `/access-requests/:id/spam`

## Lib (88)

- `lib/`: `access-requests.js`, `clear-dataset-data.js`, `clear-dataset-data.test.js`, `cohort-analytics.js`, `config.js`, `contribution-inputs.js`, `contribution-inputs.test.js`, `contribution-runner.js`, `contribution-runner.test.js`, `contribution-uploads.js`, `contribution-uploads.test.js`, `contributions-manifest.js`, `contributions-versions.js`, `contributions.js`, `dataset-metadata-summary.js`, `dataset-mets-summary.js`, `dataset-summary-refresh.js`, `dataset-wear-summary.js`, `db-init.js`, `derived-signals.js`, `docs-mermaid-render.js`, `env-path.js`, `github-client.js`, `ingest-csv.js`, `install.js`, `invitations.js`, `irb-access-report.js`, `irb-access-report.test.js`, `labs.js`, `mailer.js`, `mailer.test.js`, `migrations.js`, `project-access.js`, `project-analyses.js`, `redcap.js`, `reports.js`, `seed-docs-fixtures.js`, `signal-provenance.js`, `sql-contribution-engine.js`, `sql-ident.js`, `sql-ident.test.js`, `sql-scope.js`, `table-preview.js`, `team-modules.js`, `team-modules.test.js`, `test-sessions.js`, `usage-export.js`, `usage-export.test.js`, `viz-display.js`, `viz-queries.js`
- `lib/ai/`: `activpal-starter.js`, `agent.js`, `attachments.js`, `attachments.test.js`, `auto-model.js`, `auto-model.test.js`, `claude-code-dev.js`, `claude.js`, `contribution-starter.js`, `conversations.js`, `errors.js`, `import-spec-guide.js`, `keys.js`, `module-draft.js`, `phi.js`, `phi.test.js`, `prompt.js`, `provider.js`, `provider.test.js`, `reply.js`, `timeseries.js`, `tool-progress.js`, `tool-progress.test.js`, `tools.js`
- `lib/middleware/`: `projectDbTokenAuth.js`
- `lib/utils/`: `apiKeyCrypto.js`, `apiKeys.js`, `audit.js`, `datasetProjectLinkColumn.js`, `defs.js`, `docs.js`, `md-paths.js`, `md-render.js`, `page-html.js`, `password-validator.js`, `usage.js`, `usage.test.js`, `user.js`

## Schema tables (43)

From `CREATE TABLE` in `data/*.sql` (may lag live DB):

`w4h.access_requests` · `w4h.agent_queries` · `w4h.ai_conversations` · `w4h.ai_messages` · `w4h.audit_log` · `w4h.contribution_runs` · `w4h.contributions` · `w4h.dataset_shares` · `w4h.datasets` · `w4h.doc_types` · `w4h.docs` · `w4h.install_settings` · `w4h.invitations` · `w4h.lab_ai_settings` · `w4h.lab_branding` · `w4h.lab_members` · `w4h.labs` · `w4h.login_codes` · `w4h.measures` · `w4h.platform_ai_settings` · `w4h.project_acl_rules` · `w4h.project_analyses` · `w4h.project_datasets` · `w4h.project_db_tokens` · `w4h.project_docs` · `w4h.project_members` · `w4h.project_organizations` · `w4h.project_pages` · `w4h.project_reports` · `w4h.project_teams` · `w4h.projects` · `w4h.redcap_connections` · `w4h.signal_provenance` · `w4h.survey_responses` · `w4h.tables` · `w4h.team_ai_settings` · `w4h.team_members` · `w4h.team_modules` · `w4h.teams` · `w4h.test_sessions` · `w4h.usage_events` · `w4h.user_projects` · `w4h.users`
