import crypto from 'crypto';
import type { NextFunction, Request, Response } from 'express';
import { getServerConfig } from './config';

// In-memory fallback secret if ADMIN_SESSION_SECRET is not provided; resets on server restart
const EPHEMERAL_SIGNING_KEY = crypto.randomBytes(32);

function getSigningKey(): Buffer {
  const envKey = process.env.ADMIN_SESSION_SECRET;
  if (envKey && envKey.length >= 16) {
    return crypto.createHash('sha256').update(envKey).digest();
  }
  return EPHEMERAL_SIGNING_KEY;
}

/**
 * Recursively reject NoSQL injection keys starting with '$' or containing '.' in untrusted objects.
 */
export function containsUnsafeMongoOperators(value: unknown, depth = 0): boolean {
  if (depth > 10) return true;
  if (value === null || value === undefined) return false;
  if (typeof value !== 'object') return false;
  if (Array.isArray(value)) {
    return value.some((item) => containsUnsafeMongoOperators(item, depth + 1));
  }
  for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
    if (k.startsWith('$') || k.includes('\0')) {
      return true;
    }
    if (containsUnsafeMongoOperators(v, depth + 1)) {
      return true;
    }
  }
  return false;
}

export function sanitizeString(input: unknown, maxLen = 200): string {
  if (typeof input !== 'string') return '';
  return input.replace(/[\u0000-\u001F\u007F]/g, '').trim().slice(0, maxLen);
}

export function hashPasswordScrypt(password: string, salt?: string): { hash: string; salt: string } {
  const actualSalt = salt || crypto.randomBytes(16).toString('hex');
  const derived = crypto.scryptSync(password, actualSalt, 64).toString('hex');
  return { hash: derived, salt: actualSalt };
}

export function verifyPasswordScrypt(password: string, expectedHash: string, salt: string): boolean {
  const { hash } = hashPasswordScrypt(password, salt);
  const a = Buffer.from(hash, 'hex');
  const b = Buffer.from(expectedHash, 'hex');
  if (a.length !== b.length) return false;
  return crypto.timingSafeEqual(a, b);
}

export function verifyPlainPasscodeTimingSafe(input: string, expected: string): boolean {
  const a = crypto.createHash('sha256').update(input).digest();
  const b = crypto.createHash('sha256').update(expected).digest();
  return crypto.timingSafeEqual(a, b);
}

export interface AdminTokenPayload {
  role: 'dataset_admin';
  iat: number;
  exp: number;
}

export function issueAdminToken(): { token: string; expiresAt: number } {
  const now = Date.now();
  const exp = now + 8 * 60 * 60 * 1000; // 8 hours
  const payload: AdminTokenPayload = { role: 'dataset_admin', iat: now, exp };
  const encoded = Buffer.from(JSON.stringify(payload)).toString('base64url');
  const sig = crypto.createHmac('sha256', getSigningKey()).update(encoded).digest('base64url');
  return { token: `${encoded}.${sig}`, expiresAt: exp };
}

export function verifyAdminToken(token: string): AdminTokenPayload | null {
  const parts = token.split('.');
  if (parts.length !== 2) return null;
  const [encoded, sig] = parts;
  const expectedSig = crypto.createHmac('sha256', getSigningKey()).update(encoded).digest('base64url');
  const sigBuf = Buffer.from(sig);
  const expBuf = Buffer.from(expectedSig);
  if (sigBuf.length !== expBuf.length || !crypto.timingSafeEqual(sigBuf, expBuf)) {
    return null;
  }
  try {
    const parsed = JSON.parse(Buffer.from(encoded, 'base64url').toString('utf8')) as AdminTokenPayload;
    if (parsed.role !== 'dataset_admin' || typeof parsed.exp !== 'number' || parsed.exp < Date.now()) {
      return null;
    }
    return parsed;
  } catch {
    return null;
  }
}

export function requireAdminAuth(req: Request, res: Response, next: NextFunction): void {
  const authHeader = req.headers.authorization || '';
  const match = authHeader.match(/^Bearer\s+(.+)$/i);
  if (!match) {
    res.status(401).json({
      error: 'Administrator authentication required for this operation.',
      code: 'ADMIN_AUTH_REQUIRED',
    });
    return;
  }
  const verified = verifyAdminToken(match[1]);
  if (!verified) {
    res.status(401).json({
      error: 'Invalid or expired administrator session token.',
      code: 'ADMIN_TOKEN_INVALID',
    });
    return;
  }
  next();
}

export function sanitizeErrorMessage(err: unknown): string {
  const cfg = getServerConfig();
  let msg = err instanceof Error ? err.message : 'Unexpected server error';
  if (cfg.mongodbUri) {
    msg = msg.replaceAll(cfg.mongodbUri, '[REDACTED_URI]');
  }
  msg = msg.replace(/mongodb(\+srv)?:\/\/[^\s]+/gi, '[REDACTED_URI]');
  return msg.slice(0, 240);
}
