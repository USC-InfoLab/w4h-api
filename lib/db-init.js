import {query, SCHEMA_NAME, USERS_TABLE_NAME, USER_TABLE, tableExists} from '../db.js';
import bcrypt from 'bcrypt';
import fs from 'fs-extra';
import path from 'path';
import { fileURLToPath } from 'url';
import { runMigrations } from './migrations.js';
import { importDocs } from './utils/docs.js';
import { validatePassword } from './utils/password-validator.js';
import { issueApiKeyForUser } from './utils/apiKeys.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const SCHEMA_FILE_PATH = path.join(__dirname, '../data/schema.sql');

/**
 * Load static schema SQL file and execute it
 */
async function initSchema() {
  if (!await fs.pathExists(SCHEMA_FILE_PATH)) {
    throw new Error(`Schema SQL file not found at ${SCHEMA_FILE_PATH}`);
  }
  const schemaSql = await fs.readFile(SCHEMA_FILE_PATH, 'utf8');
  await query(schemaSql);
  await runMigrations();
}

/**
 * Initialize database - creates w4h schema and set up tables
 * Requires CREATE SCHEMA and CREATE TABLE privileges
 */
async function initializeDatabase(options = {}) {
  try {
    await initSchema();
    const docsResult = 
    await importDocs();
    return { success: true, docs: docsResult };
  } catch (error) {
    return { success: false, error: error.message };
  }
}

async function hasAnyUsers() {
  const result = await query(`SELECT COUNT(*)::int AS count FROM ${USER_TABLE};`);
  return result.rows[0].count > 0;
}

/**
 * Insert an active account and return its id. `run` is `query` from db.js or a
 * transaction client's `query` (bound), so bootstrap can share one transaction.
 */
async function insertUser(run, { name, email, hash, role }) {
  const result = await run(
    `INSERT INTO ${USER_TABLE} (name, email, password, role, status)
     VALUES ($1, $2, $3, $4, 'active')
     RETURNING id`,
    [name, email, hash, role]
  );
  return result.rows[0].id;
}

async function createInitialAdmin(options = {}) {
  try {
    const { email, password, name } = options;

    if (!email || !password) {
      return { success: false, error: 'email and password are required' };
    }

    const normalizedEmail = email.trim();

    const passwordValidation = validatePassword(password);
    if (!passwordValidation.valid) {
      return { success: false, error: passwordValidation.message };
    }

    const usersExist = await hasAnyUsers();
    if (usersExist) {
      return { success: false, error: 'Initial admin already configured' };
    }

    const hashedPassword = bcrypt.hashSync(password, +process.env.BCRYPT_ROUNDS || 12);
    const displayName = name || 'Administrator';

    const userId = await insertUser(query, {
      name: displayName,
      email: normalizedEmail,
      hash: hashedPassword,
      role: 'super_admin',
    });

    // D-16a: auto-issue a personal API key at bootstrap so the initial Super
    // admin doesn't hit a manual "Generate new key" step. Best-effort — a
    // failure here must not block account creation.
    let issuedApiKey = null;
    try {
      issuedApiKey = await issueApiKeyForUser(userId);
    } catch (err) {
      console.error('createInitialAdmin: auto-issue API key failed:', err.message);
    }

    return {
      success: true,
      user: {
        id: userId,
        email: normalizedEmail,
        name: displayName,
        role: 'super_admin',
        ...(issuedApiKey ? { api_key: issuedApiKey.api_key, api_key_prefix: issuedApiKey.api_key_prefix } : {})
      }
    };
  } catch (error) {
    if (error.code === '23505') {
      return { success: false, error: 'Email already exists' };
    }

    console.error('Initial admin creation error:', error);
    return { success: false, error: error.message };
  }
}

/**
 * Check if database is initialized
 */
async function isDatabaseInitialized() {
  try {
    return await tableExists(USERS_TABLE_NAME);
  } catch (error) {
    return false;
  }
}

export {
  insertUser,
  initializeDatabase,
  initSchema as ensureSchema,
  createInitialAdmin,
  hasAnyUsers
};
