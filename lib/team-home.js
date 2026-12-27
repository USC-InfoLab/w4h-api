/**
 * Admin home "Your studies" (MVP §15.1): one row per active project of the administered teams
 * ($1 = team ids), with what the study needs next. Metadata only; no dataset rows are read.
 * A dataset is loaded when it has registered tables. Notes are the project's own pages.
 */
export const TEAM_STUDIES_SQL = `
  SELECT
    p.id::text AS id,
    p.slug,
    p.name,
    COUNT(d.id)::int AS dataset_count,
    COUNT(d.id) FILTER (
      WHERE EXISTS (SELECT 1 FROM w4h.tables t WHERE t.dataset_id = d.id)
    )::int AS loaded_count,
    (ARRAY_AGG(d.id ORDER BY pd.approved_at) FILTER (
      WHERE d.team_id = ANY($1::uuid[])
        AND NOT EXISTS (SELECT 1 FROM w4h.tables t WHERE t.dataset_id = d.id)
    ))[1] AS empty_dataset_id,
    (SELECT MAX(cr.finished_at)
       FROM w4h.contribution_runs cr
       JOIN w4h.project_datasets x ON x.dataset_id = cr.dataset_id
      WHERE x.project_id = p.id
        AND cr.status = 'succeeded'
        AND cr.contribution_slug LIKE '%importer%') AS last_import_at,
    EXISTS (
      SELECT 1 FROM w4h.project_pages pg
      WHERE pg.project_id = p.id AND (TRIM(pg.md) <> '' OR TRIM(pg.html) <> '')
    ) AS has_notes
  FROM w4h.projects p
  LEFT JOIN w4h.project_datasets pd ON pd.project_id = p.id
  LEFT JOIN w4h.datasets d ON d.id = pd.dataset_id
  WHERE p.team_id = ANY($1::uuid[]) AND p.status = 'active'
  GROUP BY p.id, p.slug, p.name
  ORDER BY p.name ASC
`;
