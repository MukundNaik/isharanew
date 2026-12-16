import path from 'path';

export interface ServerConfig {
  port: number;
  mongodbUri: string;
  mongodbDbName: string;
  islModelPath: string;
  maxVideoMb: number;
  mlServiceUrl: string;
  adminPasscode: string;
}

function safeDecodeComponent(value: string): string {
  try {
    return decodeURIComponent(value);
  } catch {
    return value;
  }
}

/**
 * Normalizes MongoDB connection strings whose username or password contains unencoded
 * reserved characters such as `@` (e.g., `Admin@123`) by percent-encoding credentials
 * while preserving the rest of the host, path, and query string.
 */
export function normalizeMongoUri(rawUri: string): string {
  const trimmed = rawUri.trim();
  if (!trimmed) return '';

  const schemeMatch = trimmed.match(/^(mongodb(?:\+srv)?:\/\/)(.+)$/i);
  if (!schemeMatch) return trimmed;

  const scheme = schemeMatch[1];
  const rest = schemeMatch[2];

  const slashIdx = rest.indexOf('/');
  const queryIdx = rest.indexOf('?');
  const boundaryIdx =
    slashIdx >= 0 && queryIdx >= 0
      ? Math.min(slashIdx, queryIdx)
      : slashIdx >= 0
        ? slashIdx
        : queryIdx >= 0
          ? queryIdx
          : rest.length;

  const authority = rest.slice(0, boundaryIdx);
  const suffix = rest.slice(boundaryIdx);
  const lastAtIdx = authority.lastIndexOf('@');
  if (lastAtIdx < 0) return trimmed;

  const userInfo = authority.slice(0, lastAtIdx);
  const hostPart = authority.slice(lastAtIdx + 1);
  const colonIdx = userInfo.indexOf(':');
  if (colonIdx < 0) {
    const encodedUser = encodeURIComponent(safeDecodeComponent(userInfo));
    return `${scheme}${encodedUser}@${hostPart}${suffix}`;
  }

  const rawUser = userInfo.slice(0, colonIdx);
  const rawPass = userInfo.slice(colonIdx + 1);
  const encodedUser = encodeURIComponent(safeDecodeComponent(rawUser));
  const encodedPass = encodeURIComponent(safeDecodeComponent(rawPass));
  return `${scheme}${encodedUser}:${encodedPass}@${hostPart}${suffix}`;
}

export function validateSafeMongoUri(rawUri: string): { valid: boolean; normalized: string; error?: string } {
  const trimmed = rawUri.trim();
  if (!/^mongodb(\+srv)?:\/\//i.test(trimmed)) {
    return { valid: false, normalized: '', error: 'URI must begin with mongodb:// or mongodb+srv://' };
  }

  const normalized = normalizeMongoUri(trimmed);
  const withoutScheme = normalized.replace(/^mongodb(?:\+srv)?:\/\//i, '');
  const boundary = withoutScheme.search(/[/?]/);
  const authority = boundary >= 0 ? withoutScheme.slice(0, boundary) : withoutScheme;
  const lastAt = authority.lastIndexOf('@');
  const hostList = (lastAt >= 0 ? authority.slice(lastAt + 1) : authority).split(',');

  if (hostList.length === 0 || !hostList[0]) {
    return { valid: false, normalized: '', error: 'MongoDB URI must specify a cluster hostname.' };
  }

  for (const hostEntry of hostList) {
    const hostname = hostEntry.trim().split(':')[0].toLowerCase().replace(/^\[|\]$/g, '');
    if (
      !hostname ||
      hostname === 'localhost' ||
      hostname === '::1' ||
      hostname === '0.0.0.0' ||
      hostname.startsWith('127.') ||
      hostname.startsWith('10.') ||
      hostname.startsWith('192.168.') ||
      hostname.startsWith('169.254.') ||
      /^172\.(1[6-9]|2\d|3[01])\./.test(hostname)
    ) {
      return { valid: false, normalized: '', error: 'Loopback and private network MongoDB hosts are blocked.' };
    }
  }

  return { valid: true, normalized };
}

export function getServerConfig(): ServerConfig {
  const rawMaxMb = Number(process.env.MAX_VIDEO_MB || '50');
  const maxVideoMb = Number.isFinite(rawMaxMb) && rawMaxMb > 0 && rawMaxMb <= 500 ? rawMaxMb : 50;

  return {
    port: Number(process.env.PORT || 3000),
    mongodbUri: normalizeMongoUri(process.env.MONGODB_URI || ''),
    mongodbDbName: (process.env.MONGODB_DB_NAME || 'ishara_db').trim() || 'ishara_db',
    islModelPath: path.resolve(process.cwd(), (process.env.ISL_MODEL_PATH || './models/ishara_isl_model').trim()),
    maxVideoMb,
    mlServiceUrl: (process.env.ML_SERVICE_URL || '').trim(),
    adminPasscode: (process.env.ADMIN_PASSCODE || '').trim(),
  };
}
