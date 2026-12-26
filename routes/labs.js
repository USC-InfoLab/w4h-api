/**
 * Labs (ADR-036): the group of teams an Admin runs, with its own name, logo or wordmark,
 * AI key and usage. AI settings live under /ai/settings/lab/:labId.
 */
import express from 'express';
import { authenticate } from '../auth.js';
import { query } from '../db.js';
import { isSuperAdmin, canCreateTeamsAsync } from '../lib/utils/user.js';
import { writeAuditLogSafe } from '../lib/utils/audit.js';
import { insertTeamWithAdmin } from './teams.js';
import {
  WORDMARK_MAX,
  getLab,
  isLabAdmin,
  isOnLab,
  listLabsForUser,
  listLabTeams,
  listLabAdmins,
  addLabAdmin,
  removeLabAdmin,
  parseLogoDataUrl,
  setLabLogo,
  clearLabLogo,
  getLabLogo,
  countTeamsInLab,
  labAdminsStrandedWithout,
  deactivateLab,
  reactivateLab,
  deleteEmptyLab,
} from '../lib/labs.js';

const router = express.Router();

router.get('/', authenticate, listMyLabs);
router.post('/', authenticate, createLab);
router.get('/:id', authenticate, readLab);
router.patch('/:id', authenticate, updateLab);
router.delete('/:id', authenticate, deleteLab);
router.get('/:id/logo', authenticate, readLogo);
router.put('/:id/logo', authenticate, writeLogo);
router.delete('/:id/logo', authenticate, deleteLogo);
router.post('/:id/admins', authenticate, addAdmin);
router.delete('/:id/admins/:userId', authenticate, deleteAdmin);

function deny(res, status, error) {
  return res.status(status).json({ error });
}

async function requireLabAdmin(req, res) {
  if (isSuperAdmin(req.user?.role)) {
    deny(res, 403, 'Super admins do not manage labs.');
    return false;
  }
  if (!(await isLabAdmin(req.user, req.params.id))) {
    deny(res, 403, 'Lab Admin required');
    return false;
  }
  return true;
}

/**
 * Deactivate, reactivate and delete (ADR-036 §8) are self-service for the lab's own Admin, same
 * as every other lab action — but keep the Super admin as a backstop over any lab (abuse, or every
 * Admin of a lab has left), unlike `requireLabAdmin` above which shuts Super admin out entirely.
 */
async function requireLabAdminOrSuperAdmin(req, res) {
  if (isSuperAdmin(req.user?.role)) return true;
  if (!(await isLabAdmin(req.user, req.params.id))) {
    deny(res, 403, 'Lab Admin required');
    return false;
  }
  return true;
}

async function listMyLabs(req, res) {
  try {
    res.json(await listLabsForUser(req.user.id));
  } catch (error) {
    console.error('listMyLabs:', error);
    res.status(500).json({ error: error.message });
  }
}

/** POST /labs { name, team_name? } — new lab with its first team; the caller is its Admin. */
async function createLab(req, res) {
  if (isSuperAdmin(req.user?.role)) {
    return deny(res, 403, 'Super admins do not create labs. Approve an access request; the Admin creates their own lab.');
  }
  if (!(await canCreateTeamsAsync(req.user))) return deny(res, 403, 'Unauthorized');
  try {
    const name = String(req.body?.name || '').trim();
    if (!name) return deny(res, 400, 'name is required');
    const teamName = String(req.body?.team_name || '').trim() || name;
    const team = await insertTeamWithAdmin(query, {
      name: teamName,
      userId: req.user.id,
      labName: name,
    });
    await writeAuditLogSafe(req, {
      action: 'lab.create',
      resourceType: 'lab',
      resourceId: team.lab_id,
      details: { name, first_team_id: team.id },
    });
    res.status(201).json({ lab: await getLab(team.lab_id), team });
  } catch (error) {
    if (error.status) return deny(res, error.status, error.message);
    console.error('createLab:', error);
    res.status(500).json({ error: error.message });
  }
}

async function readLab(req, res) {
  try {
    const labId = req.params.id;
    if (!(await isOnLab(req.user, labId))) return deny(res, 403, 'Unauthorized');
    const lab = await getLab(labId);
    if (!lab) return deny(res, 404, 'Lab not found');
    const admin = await isLabAdmin(req.user, labId);
    res.json({
      ...lab,
      role: admin ? 'admin' : 'member',
      teams: await listLabTeams(labId),
      admins: admin ? await listLabAdmins(labId) : [],
    });
  } catch (error) {
    console.error('readLab:', error);
    res.status(500).json({ error: error.message });
  }
}

/** PATCH /labs/:id { name?, wordmark? } — wordmark '' or null clears it. */
/** PATCH /labs/:id { status: 'active' | 'deactivated' } — ADR-036 §8. Self-service with a Super-admin backstop. */
async function setLabStatus(req, res, status) {
  if (!(await requireLabAdminOrSuperAdmin(req, res))) return;
  const labId = req.params.id;
  try {
    const lab = await getLab(labId);
    if (!lab) return deny(res, 404, 'Lab not found');
    if (lab.status === status) return res.json(lab);
    if (status === 'deactivated') {
      const stranded = await labAdminsStrandedWithout(labId);
      if (stranded.length) {
        return deny(
          res,
          409,
          `This would leave ${stranded.map((a) => a.name || a.email).join(', ')} with no active lab. Give them another lab first.`
        );
      }
      const deactivatedTeamIds = await deactivateLab(query, labId);
      for (const teamId of deactivatedTeamIds) {
        await writeAuditLogSafe(req, {
          action: 'team.deactivate', resourceType: 'team', resourceId: teamId, details: { via_lab: labId },
        });
      }
      await writeAuditLogSafe(req, {
        action: 'lab.deactivate', resourceType: 'lab', resourceId: labId,
        details: { name: lab.name, teams_deactivated: deactivatedTeamIds },
      });
    } else {
      await reactivateLab(query, labId);
      await writeAuditLogSafe(req, {
        action: 'lab.reactivate', resourceType: 'lab', resourceId: labId, details: { name: lab.name },
      });
    }
    res.json(await getLab(labId));
  } catch (error) {
    if (error.status) return deny(res, error.status, error.message);
    console.error('setLabStatus:', error);
    res.status(500).json({ error: error.message });
  }
}

/** DELETE /labs/:id — hard-delete, only once the lab has zero teams (ADR-036 §8, amends ADR-010). */
async function deleteLab(req, res) {
  if (!(await requireLabAdminOrSuperAdmin(req, res))) return;
  const labId = req.params.id;
  try {
    const stranded = await labAdminsStrandedWithout(labId);
    if (stranded.length) {
      return deny(
        res,
        409,
        `This would leave ${stranded.map((a) => a.name || a.email).join(', ')} with no active lab. Give them another lab first.`
      );
    }
    const teamCount = await countTeamsInLab(labId);
    if (teamCount > 0) {
      return deny(res, 409, 'This lab still has a team. Move it to another lab, or deactivate the lab instead.');
    }
    const snapshot = await deleteEmptyLab(query, labId);
    if (!snapshot) return deny(res, 404, 'Lab not found');
    await writeAuditLogSafe(req, {
      action: 'lab.delete',
      resourceType: 'lab',
      resourceId: labId,
      details: { name: snapshot.name, slug: snapshot.slug, admins: snapshot.admins },
    });
    res.status(204).end();
  } catch (error) {
    if (error.status) return deny(res, error.status, error.message);
    console.error('deleteLab:', error);
    res.status(500).json({ error: error.message });
  }
}

async function updateLab(req, res) {
  if (Object.prototype.hasOwnProperty.call(req.body || {}, 'status')) {
    const status = String(req.body.status || '').trim();
    if (status !== 'active' && status !== 'deactivated') return deny(res, 400, 'Invalid status');
    return setLabStatus(req, res, status);
  }
  if (!(await requireLabAdmin(req, res))) return;
  try {
    const sets = [];
    const params = [];
    if (req.body?.name != null) {
      const name = String(req.body.name).trim();
      if (!name) return deny(res, 400, 'Name cannot be empty');
      params.push(name);
      sets.push(`name = $${params.length}`);
    }
    if (Object.prototype.hasOwnProperty.call(req.body || {}, 'wordmark')) {
      const wordmark = String(req.body.wordmark || '').trim();
      if (wordmark.length > WORDMARK_MAX) {
        return deny(res, 400, `Wordmark must be at most ${WORDMARK_MAX} characters`);
      }
      params.push(wordmark || null);
      sets.push(`wordmark = $${params.length}`);
    }
    if (!sets.length) return deny(res, 400, 'No updates provided');
    params.push(req.params.id);
    await query(
      `UPDATE w4h.labs SET ${sets.join(', ')}, updated_at = now() WHERE id = $${params.length}::uuid`,
      params
    );
    await writeAuditLogSafe(req, {
      action: 'lab.update',
      resourceType: 'lab',
      resourceId: req.params.id,
      details: { name: req.body?.name, wordmark: req.body?.wordmark },
    });
    res.json(await getLab(req.params.id));
  } catch (error) {
    console.error('updateLab:', error);
    res.status(500).json({ error: error.message });
  }
}

async function readLogo(req, res) {
  try {
    if (!(await isOnLab(req.user, req.params.id))) return deny(res, 403, 'Unauthorized');
    const logo = await getLabLogo(req.params.id);
    if (!logo) return deny(res, 404, 'No logo');
    const bytes = Buffer.isBuffer(logo.logo) ? logo.logo : Buffer.from(logo.logo);
    res.set('Content-Type', logo.logo_mime);
    res.set('X-Content-Type-Options', 'nosniff');
    res.set('Content-Security-Policy', "default-src 'none'");
    res.set('Cache-Control', 'private, max-age=0, must-revalidate');
    res.send(bytes);
  } catch (error) {
    console.error('readLogo:', error);
    res.status(500).json({ error: error.message });
  }
}

/** PUT /labs/:id/logo { data_url } — PNG, JPEG or WebP, at most 256 KB. */
async function writeLogo(req, res) {
  if (!(await requireLabAdmin(req, res))) return;
  try {
    const parsed = parseLogoDataUrl(req.body?.data_url);
    await setLabLogo(req.params.id, parsed, req.user.id);
    await writeAuditLogSafe(req, {
      action: 'lab.logo.update',
      resourceType: 'lab',
      resourceId: req.params.id,
      details: { mime: parsed.mime, bytes: parsed.bytes.length },
    });
    res.json(await getLab(req.params.id));
  } catch (error) {
    if (error.status) return deny(res, error.status, error.message);
    console.error('writeLogo:', error);
    res.status(500).json({ error: error.message });
  }
}

async function deleteLogo(req, res) {
  if (!(await requireLabAdmin(req, res))) return;
  try {
    await clearLabLogo(req.params.id);
    await writeAuditLogSafe(req, {
      action: 'lab.logo.update', resourceType: 'lab', resourceId: req.params.id, details: { removed: true },
    });
    res.json(await getLab(req.params.id));
  } catch (error) {
    console.error('deleteLogo:', error);
    res.status(500).json({ error: error.message });
  }
}

/** POST /labs/:id/admins { email | user_id } — an existing account becomes Admin of the lab. */
async function addAdmin(req, res) {
  if (!(await requireLabAdmin(req, res))) return;
  try {
    const email = String(req.body?.email || '').trim().toLowerCase();
    const userId = Number(req.body?.user_id);
    const found = Number.isInteger(userId)
      ? await query(`SELECT id, role, status FROM w4h.users WHERE id = $1`, [userId])
      : await query(`SELECT id, role, status FROM w4h.users WHERE lower(trim(email)) = $1`, [email]);
    const target = found.rows[0];
    if (!target) return deny(res, 404, 'No account with that email');
    if (isSuperAdmin(target.role)) return deny(res, 400, 'Super admins are not lab members');
    if (target.status === 'discontinued') return deny(res, 400, 'That account is discontinued');
    await addLabAdmin(query, req.params.id, target.id);
    await writeAuditLogSafe(req, {
      action: 'lab.admin.add', resourceType: 'lab', resourceId: req.params.id, details: { user_id: target.id },
    });
    res.status(201).json({ admins: await listLabAdmins(req.params.id) });
  } catch (error) {
    if (error.status) return deny(res, error.status, error.message);
    console.error('addAdmin:', error);
    res.status(500).json({ error: error.message });
  }
}

async function deleteAdmin(req, res) {
  if (!(await requireLabAdmin(req, res))) return;
  try {
    const userId = Number(req.params.userId);
    if (!Number.isInteger(userId)) return deny(res, 400, 'Invalid user id');
    // ADR-004: an Admin cannot remove themselves; another Admin does.
    if (userId === Number(req.user.id)) return deny(res, 400, 'You cannot remove yourself. Ask another Admin.');
    const removed = await removeLabAdmin(query, req.params.id, userId);
    if (!removed) return deny(res, 404, 'Not an Admin of this lab');
    await writeAuditLogSafe(req, {
      action: 'lab.admin.remove', resourceType: 'lab', resourceId: req.params.id, details: { user_id: userId },
    });
    res.json({ admins: await listLabAdmins(req.params.id) });
  } catch (error) {
    if (error.status) return deny(res, error.status, error.message);
    console.error('deleteAdmin:', error);
    res.status(500).json({ error: error.message });
  }
}

export default router;
