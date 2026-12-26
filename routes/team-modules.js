import express from 'express';
import { authenticateJwtOrApiKey } from '../auth.js';
import { isTeamAdminOnTeam, isTeamMemberOnTeam } from '../lib/utils/user.js';
import { writeAuditLogSafe } from '../lib/utils/audit.js';
import {
  listTeamModules,
  getTeamModule,
  zipTeamModule,
  upsertTeamModule,
  updateTeamModule,
  deleteTeamModule,
  getTeamModuleFiles,
  packageFromFiles,
  inspectModuleFiles,
  submitTeamModule,
} from '../lib/team-modules.js';
import { executeSqlPackage } from '../lib/sql-contribution-engine.js';

const router = express.Router();

async function requireMember(req, res) {
  const teamId = req.params.teamId;
  const ok = await isTeamMemberOnTeam(req.user.id, teamId, req.user.role);
  if (!ok) {
    res.status(403).json({ error: 'You are not a member of this team.' });
    return null;
  }
  return teamId;
}

async function requireAdmin(req, res) {
  const teamId = req.params.teamId;
  const ok = await isTeamAdminOnTeam(req.user.id, teamId, req.user.role);
  if (!ok) {
    res.status(403).json({ error: 'Only a team Admin can change team modules.' });
    return null;
  }
  return teamId;
}

router.get('/:teamId/modules', authenticateJwtOrApiKey, async (req, res) => {
  try {
    const teamId = await requireMember(req, res);
    if (!teamId) return;
    const isAdmin = await isTeamAdminOnTeam(req.user.id, teamId, req.user.role);
    res.json({ modules: await listTeamModules(teamId, { isAdmin }) });
  } catch (err) {
    console.error('team modules list:', err);
    res.status(500).json({ error: err.message });
  }
});

router.post('/:teamId/modules', authenticateJwtOrApiKey, async (req, res) => {
  try {
    const teamId = await requireAdmin(req, res);
    if (!teamId) return;
    const row = await upsertTeamModule(teamId, req.user.id, req.body || {});
    writeAuditLogSafe(req, {
      action: 'team.module.save',
      resourceType: 'team_module',
      resourceId: row.slug,
      details: { team_id: teamId, slug: row.slug },
    });
    res.status(201).json(row);
  } catch (err) {
    res.status(err.status || 500).json({ error: err.message });
  }
});

router.get('/:teamId/modules/:slug/zip', authenticateJwtOrApiKey, async (req, res) => {
  try {
    const teamId = await requireMember(req, res);
    if (!teamId) return;
    const zip = await zipTeamModule(teamId, req.params.slug);
    if (zip == null) return res.status(404).json({ error: 'Not found' });
    if (!zip.length) return res.status(404).json({ error: 'This module has no files.' });
    res.setHeader('Content-Type', 'application/zip');
    res.setHeader('Content-Disposition', `attachment; filename="${req.params.slug}.zip"`);
    res.send(zip);
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

router.post('/:teamId/modules/:slug/sql', authenticateJwtOrApiKey, async (req, res) => {
  try {
    const teamId = await requireMember(req, res);
    if (!teamId) return;
    const files = await getTeamModuleFiles(teamId, req.params.slug);
    if (!files) return res.status(404).json({ error: 'Not found' });
    const inspected = inspectModuleFiles(files);
    if (inspected.kind !== 'sql') {
      return res.status(400).json({
        error: 'Only SQL team modules can preview in the app. Download the zip and run other kinds locally. W4H does not run run.sh.',
      });
    }
    const { manifest, template } = inspected.template
      ? inspected
      : packageFromFiles(files);
    const body = { ...(req.body || {}) };
    const writeBack = body.write_back === true;
    if (writeBack) {
      const admin = await isTeamAdminOnTeam(req.user.id, teamId, req.user.role);
      if (!admin) return res.status(403).json({ error: 'Only a team Admin can write a derived signal from a team module.' });
    } else {
      body.write_back = false;
    }
    const result = await executeSqlPackage(req.user, body.dataset_id, {
      slug: `team:${req.params.slug}`,
      version: null,
      measures: [],
      manifest,
      template,
    }, body);
    if (!result.ok) return res.status(result.status || 400).json({ error: result.error });
    writeAuditLogSafe(req, {
      action: writeBack ? 'team.module.sql.write' : 'team.module.sql.preview',
      resourceType: 'team_module',
      resourceId: req.params.slug,
      details: { team_id: teamId, dataset_id: body.dataset_id, write_back: writeBack },
    });
    res.json(result);
  } catch (err) {
    res.status(err.status || 500).json({ error: err.message });
  }
});

router.get('/:teamId/modules/:slug', authenticateJwtOrApiKey, async (req, res) => {
  try {
    const teamId = await requireMember(req, res);
    if (!teamId) return;
    const row = await getTeamModule(teamId, req.params.slug);
    if (!row) return res.status(404).json({ error: 'Not found' });
    res.json(row);
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

router.patch('/:teamId/modules/:slug', authenticateJwtOrApiKey, async (req, res) => {
  try {
    const teamId = await requireAdmin(req, res);
    if (!teamId) return;
    const row = await updateTeamModule(teamId, req.params.slug, req.user.id, req.body || {});
    if (!row) return res.status(404).json({ error: 'Not found' });
    writeAuditLogSafe(req, {
      action: 'team.module.update',
      resourceType: 'team_module',
      resourceId: req.params.slug,
      details: { team_id: teamId, status: row.status },
    });
    res.json(row);
  } catch (err) {
    res.status(err.status || 500).json({ error: err.message });
  }
});

// Share with the W4H community: Admin submits the linked public repo for the catalog.
router.post('/:teamId/modules/:slug/submit', authenticateJwtOrApiKey, async (req, res) => {
  try {
    const teamId = await requireAdmin(req, res);
    if (!teamId) return;
    const row = await submitTeamModule(teamId, req.params.slug, req.user.id, { note: req.body?.note });
    if (!row) return res.status(404).json({ error: 'Not found' });
    writeAuditLogSafe(req, {
      action: 'team.module.submit',
      resourceType: 'team_module',
      resourceId: req.params.slug,
      details: { team_id: teamId, repo_url: row.repo_url, repo_tag: row.repo_tag },
    });
    res.json(row);
  } catch (err) {
    res.status(err.status || 500).json({ error: err.message });
  }
});

router.delete('/:teamId/modules/:slug', authenticateJwtOrApiKey, async (req, res) => {
  try {
    const teamId = await requireAdmin(req, res);
    if (!teamId) return;
    const ok = await deleteTeamModule(teamId, req.params.slug);
    if (!ok) return res.status(404).json({ error: 'Not found' });
    writeAuditLogSafe(req, {
      action: 'team.module.delete',
      resourceType: 'team_module',
      resourceId: req.params.slug,
      details: { team_id: teamId },
    });
    res.json({ ok: true });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

export default router;
