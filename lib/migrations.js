/**
 * Ordered, recorded migrations (ADR-031 §9). schema.sql stays safe to re-run on every start; a
 * rename, drop or data change goes in data/migrations/NNN-name.sql and runs exactly once.
 * Any failure rolls back that migration and throws, so the new API does not start.
 */
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { getPool } from '../db.js';

const DIR = path.join(path.dirname(fileURLToPath(import.meta.url)), '../data/migrations');
const LOCK_KEY = 4831031; // one migrator at a time

export function listMigrations(dir = DIR) {
  if (!fs.existsSync(dir)) return [];
  return fs.readdirSync(dir).filter((f) => /^\d{3}-[\w-]+\.sql$/.test(f)).sort();
}

export async function runMigrations({ dir = DIR, pool = getPool() } = {}) {
  const client = await pool.connect();
  const applied = [];
  try {
    await client.query('SELECT pg_advisory_lock($1)', [LOCK_KEY]);
    await client.query(`CREATE TABLE IF NOT EXISTS w4h.schema_migrations (
      name text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())`);
    const done = new Set((await client.query('SELECT name FROM w4h.schema_migrations')).rows.map((r) => r.name));
    for (const name of listMigrations(dir)) {
      if (done.has(name)) continue;
      try {
        await client.query('BEGIN');
        await client.query(fs.readFileSync(path.join(dir, name), 'utf8'));
        await client.query('INSERT INTO w4h.schema_migrations (name) VALUES ($1)', [name]);
        await client.query('COMMIT');
        applied.push(name);
      } catch (err) {
        await client.query('ROLLBACK').catch(() => {});
        throw new Error(`Migration ${name} failed and was rolled back: ${err.message}`);
      }
    }
    return applied;
  } finally {
    await client.query('SELECT pg_advisory_unlock($1)', [LOCK_KEY]).catch(() => {});
    client.release();
  }
}
