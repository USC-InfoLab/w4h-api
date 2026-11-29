/** Pilot install facts (ADR-031). */
import { query } from '../db.js';
import { isSuperAdmin } from './utils/user.js';

export const isPilot = () => process.env.W4H_INSTALL_TYPE === 'pilot';

export async function isInstallOwner(user) {
  if (!isPilot() || !user?.id) return false;
  const r = await query(`SELECT value FROM w4h.install_settings WHERE key = 'install_owner'`);
  return r.rows[0]?.value === String(user.id);
}

/** Mail settings: Super admin anywhere; on a pilot install also the person who installed it. */
export async function requireMailAdmin(req, res, next) {
  try {
    if (isSuperAdmin(req.user?.role) || await isInstallOwner(req.user)) return next();
    return res.status(403).json({ success: false, error: 'Access denied.' });
  } catch (err) {
    return next(err);
  }
}
