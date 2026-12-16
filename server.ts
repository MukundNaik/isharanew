import 'dotenv/config';
import crypto from 'crypto';
import express, { type Request, type Response } from 'express';
import fs from 'fs';
import multer from 'multer';
import path from 'path';
import { fileURLToPath } from 'url';
import { getServerConfig } from './server/config';
import { mongoManager, type AdminAuthDoc } from './server/db';
import { isGeminiVisionConfigured, recognizeSignWithGemini, summarizeHandPostureFromFrames } from './server/geminiRecognizer';
import { DATASET_CATEGORY_META, EVERYDAY_ISL_GESTURES, INITIAL_ISL_LABELS, VERIFIED_ISL_CURRICULUM } from './server/islTaxonomy';
import { evaluateDiskModelManifest, inspectModelsAndMlService } from './server/modelInspector';
import {
  containsUnsafeMongoOperators,
  hashPasswordScrypt,
  issueAdminToken,
  requireAdminAuth,
  sanitizeErrorMessage,
  sanitizeString,
  verifyAdminToken,
  verifyPasswordScrypt,
  verifyPlainPasscodeTimingSafe,
} from './server/security';
import { buildSignerIndependentSplit } from './server/splitEvaluation';
import { FEATURE_DIMENSION, validateFeatureVector176 } from './src/lib/featureSchema176';
import type {
  DatasetCategoryKey,
  DatasetLabelRecord,
  DatasetSampleRecord,
  EverydayGestureStatusItem,
  LightingCondition,
  ModelArchitecture,
  ModelVersionRecord,
  MultimodalFrame,
  RecognitionHistoryRecord,
  SignSampleType,
  VideoUploadRecord,
} from './src/types/ishara';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// In-memory fallback for first-run admin claim when MongoDB is not yet connected
let inMemoryAdminFallback: AdminAuthDoc | null = null;

// Allowlisted MediaPipe .task model URLs (never accept user-supplied URLs)
const ALLOWED_MEDIAPIPE_MODELS: Record<string, string> = {
  'hand_landmarker.task':
    'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
  'pose_landmarker_lite.task':
    'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
  'face_landmarker.task':
    'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
};

const MODEL_CACHE_DIR = path.resolve(__dirname, '.cache/mediapipe_models');

async function getAdminAuthRecord(): Promise<AdminAuthDoc | null> {
  const cols = await mongoManager.getTypedCollections();
  if (cols) {
    const doc = await cols.adminAuth.findOne({ key: 'primary_admin' });
    if (doc) return doc;
  }
  return inMemoryAdminFallback;
}

type CandidateEntry = {
  label: string;
  englishTranslation: string;
  kannadaTranslation: string;
  islGloss: string;
};

let cachedCandidateMap: Map<string, CandidateEntry> | null = null;
let cachedCandidateAtMs = 0;

function getSeedCandidateMap(): Map<string, CandidateEntry> {
  return new Map(
    INITIAL_ISL_LABELS.map((item) => [
      item.label,
      {
        label: item.label,
        englishTranslation: item.englishTranslation,
        kannadaTranslation: item.kannadaTranslation,
        islGloss: item.islGloss,
      },
    ])
  );
}

function getFastCandidateMap(): Map<string, CandidateEntry> {
  if (!cachedCandidateMap) {
    cachedCandidateMap = getSeedCandidateMap();
  }
  const now = Date.now();
  if (now - cachedCandidateAtMs > 30_000) {
    cachedCandidateAtMs = now;
    const colsFast = mongoManager.getTypedCollectionsFast();
    if (colsFast) {
      void colsFast.labels
        .find({}, { projection: { _id: 0 } })
        .toArray()
        .then((customLabels) => {
          const nextMap = getSeedCandidateMap();
          for (const cl of customLabels) {
            nextMap.set(cl.label, {
              label: cl.label,
              englishTranslation: cl.englishTranslation,
              kannadaTranslation: cl.kannadaTranslation,
              islGloss: cl.islGloss,
            });
          }
          cachedCandidateMap = nextMap;
        })
        .catch(() => {});
    }
  }
  return cachedCandidateMap;
}

async function createServer() {
  const cfg = getServerConfig();
  const app = express();

  app.set('trust proxy', 1);

  // Baseline security headers
  app.use((_req, res, next) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
    next();
  });

  app.use(express.json({ limit: '15mb' }));

  // Block NoSQL operator injection across JSON bodies and query strings
  app.use((req, res, next) => {
    if (containsUnsafeMongoOperators(req.body) || containsUnsafeMongoOperators(req.query)) {
      res.status(400).json({ error: 'Invalid request payload structure.' });
      return;
    }
    next();
  });

  // Serve MediaPipe WASM files locally from node_modules
  const wasmDir = path.resolve(__dirname, 'node_modules/@mediapipe/tasks-vision/wasm');
  if (fs.existsSync(wasmDir)) {
    app.use('/mediapipe/wasm', express.static(wasmDir, { maxAge: '7d' }));
  }

  // Serve allowlisted MediaPipe .task model files with local disk caching
  app.get('/mediapipe/models/:filename', async (req: Request, res: Response) => {
    const filename = sanitizeString(req.params.filename, 64);
    const upstreamUrl = ALLOWED_MEDIAPIPE_MODELS[filename];
    if (!upstreamUrl) {
      res.status(404).json({ error: 'Unknown MediaPipe model asset.' });
      return;
    }

    try {
      fs.mkdirSync(MODEL_CACHE_DIR, { recursive: true });
      const localPath = path.resolve(MODEL_CACHE_DIR, filename);
      if (!localPath.startsWith(MODEL_CACHE_DIR + path.sep)) {
        res.status(400).json({ error: 'Invalid model path.' });
        return;
      }

      if (fs.existsSync(localPath)) {
        res.setHeader('Content-Type', 'application/octet-stream');
        res.setHeader('Cache-Control', 'public, max-age=604800');
        fs.createReadStream(localPath).pipe(res);
        return;
      }

      const upstream = await fetch(upstreamUrl);
      if (!upstream.ok) {
        res.status(502).json({ error: 'Unable to fetch MediaPipe model asset.' });
        return;
      }
      const buffer = Buffer.from(await upstream.arrayBuffer());
      fs.writeFileSync(localPath, buffer);
      res.setHeader('Content-Type', 'application/octet-stream');
      res.setHeader('Cache-Control', 'public, max-age=604800');
      res.send(buffer);
    } catch (err) {
      res.status(502).json({ error: sanitizeErrorMessage(err) });
    }
  });

  // ---------------------------------------------------------------------------
  // SYSTEM STATUS & SESSION HEARTBEAT
  // ---------------------------------------------------------------------------
  app.get('/api/system/status', async (_req: Request, res: Response) => {
    try {
      const [mongoStatus, modelInspection, adminDoc] = await Promise.all([
        mongoManager.getHealthStatus(),
        inspectModelsAndMlService(),
        getAdminAuthRecord(),
      ]);

      let recognitionSessions: number | null = null;
      let uploadedVideos: number | null = null;
      let datasetSamples: number | null = null;
      let datasetLabels: number | null = null;
      let modelVersions: number | null = null;
      let recentActivity: RecognitionHistoryRecord[] = [];

      const cols = await mongoManager.getTypedCollections();
      if (cols) {
        const [rCount, vCount, sCount, lCount, mCount, recent] = await Promise.all([
          cols.history.countDocuments(),
          cols.uploads.countDocuments(),
          cols.samples.countDocuments(),
          cols.labels.countDocuments(),
          cols.models.countDocuments(),
          cols.history.find({}, { projection: { _id: 0 } }).sort({ timestamp: -1 }).limit(8).toArray(),
        ]);
        recognitionSessions = rCount;
        uploadedVideos = vCount;
        datasetSamples = sCount;
        datasetLabels = lCount;
        modelVersions = mCount;
        recentActivity = recent;
      }

      res.json({
        appReady: true,
        timestamp: new Date().toISOString(),
        mongodb: mongoStatus,
        mlService: modelInspection.mlService,
        models: modelInspection.models,
        visionFallback: {
          available: isGeminiVisionConfigured(),
          model: 'gemini-3.5-flash-lite',
          message: isGeminiVisionConfigured()
            ? 'Multimodal Vision recognition ready for live camera and video frames.'
            : 'GEMINI_API_KEY not configured on server.',
        },
        config: {
          maxVideoMb: cfg.maxVideoMb,
          featureDimension: FEATURE_DIMENSION,
          modelPathConfigured: Boolean(process.env.ISL_MODEL_PATH),
          adminAuthRequired: true,
          adminClaimed: Boolean(cfg.adminPasscode) || Boolean(adminDoc),
        },
        stats: {
          recognitionSessions,
          uploadedVideos,
          datasetSamples,
          datasetLabels,
          modelVersions,
          recentActivity,
        },
      });
    } catch (err) {
      res.status(500).json({ error: sanitizeErrorMessage(err) });
    }
  });

  app.post('/api/sessions/ping', async (req: Request, res: Response) => {
    const sessionId = sanitizeString(req.body?.sessionId, 80) || crypto.randomUUID();
    const clientType = sanitizeString(req.body?.clientType, 40) || 'web';
    const cols = await mongoManager.getTypedCollections();
    if (!cols) {
      res.json({ persisted: false, sessionId, message: 'MongoDB not connected; session tracked locally only.' });
      return;
    }
    const now = new Date().toISOString();
    await cols.sessions.updateOne(
      { sessionId },
      { $set: { lastActiveAt: now, clientType }, $setOnInsert: { sessionId, startedAt: now } },
      { upsert: true }
    );
    res.json({ persisted: true, sessionId });
  });

  app.post('/api/system/mongodb/connect', requireAdminAuth, async (req: Request, res: Response) => {
    const uri = typeof req.body?.uri === 'string' ? req.body.uri.trim() : '';
    const dbName = sanitizeString(req.body?.dbName, 64) || cfg.mongodbDbName;
    if (!uri) {
      res.status(400).json({ error: 'MongoDB Atlas connection string is required.' });
      return;
    }

    const result = await mongoManager.connectWithRuntimeUri(uri, dbName);
    cachedCandidateAtMs = 0; // Refresh labels cache on next lookup
    if (!result.connected) {
      res.status(400).json({ error: result.message, mongodb: result });
      return;
    }
    res.json({ mongodb: result });
  });

  // ---------------------------------------------------------------------------
  // ADMIN AUTHENTICATION (First-Run Claim or ADMIN_PASSCODE)
  // ---------------------------------------------------------------------------
  app.get('/api/admin/status', async (req: Request, res: Response) => {
    const adminDoc = await getAdminAuthRecord();
    const authHeader = req.headers.authorization || '';
    const tokenMatch = authHeader.match(/^Bearer\s+(.+)$/i);
    const authenticated = tokenMatch ? Boolean(verifyAdminToken(tokenMatch[1])) : false;

    res.json({
      envPasscodeConfigured: Boolean(cfg.adminPasscode),
      claimed: Boolean(cfg.adminPasscode) || Boolean(adminDoc),
      authenticated,
    });
  });

  app.post('/api/admin/claim', async (req: Request, res: Response) => {
    if (cfg.adminPasscode) {
      res.status(409).json({
        error: 'ADMIN_PASSCODE is configured in server environment. Sign in with the configured passcode.',
      });
      return;
    }

    const existing = await getAdminAuthRecord();
    if (existing) {
      res.status(409).json({
        error: 'Administrator passcode has already been claimed. Please sign in.',
      });
      return;
    }

    const passcode = typeof req.body?.passcode === 'string' ? req.body.passcode : '';
    if (passcode.length < 8 || passcode.length > 128) {
      res.status(400).json({ error: 'Passcode must be between 8 and 128 characters.' });
      return;
    }

    const { hash, salt } = hashPasswordScrypt(passcode);
    const doc: AdminAuthDoc = {
      key: 'primary_admin',
      passwordHash: hash,
      salt,
      claimedAt: new Date().toISOString(),
    };

    const cols = await mongoManager.getTypedCollections();
    if (cols) {
      try {
        await cols.adminAuth.insertOne(doc);
      } catch {
        res.status(409).json({ error: 'Administrator passcode already claimed.' });
        return;
      }
    } else {
      inMemoryAdminFallback = doc;
    }

    const issued = issueAdminToken();
    res.status(201).json({
      token: issued.token,
      expiresAt: issued.expiresAt,
      persistedToMongo: Boolean(cols),
    });
  });

  app.post('/api/admin/login', async (req: Request, res: Response) => {
    const passcode = typeof req.body?.passcode === 'string' ? req.body.passcode : '';
    if (!passcode) {
      res.status(400).json({ error: 'Passcode is required.' });
      return;
    }

    if (cfg.adminPasscode) {
      if (!verifyPlainPasscodeTimingSafe(passcode, cfg.adminPasscode)) {
        res.status(401).json({ error: 'Invalid administrator passcode.' });
        return;
      }
      const issued = issueAdminToken();
      res.json({ token: issued.token, expiresAt: issued.expiresAt });
      return;
    }

    const adminDoc = await getAdminAuthRecord();
    if (!adminDoc) {
      res.status(400).json({ error: 'No administrator passcode claimed yet. Claim one first.' });
      return;
    }

    if (!verifyPasswordScrypt(passcode, adminDoc.passwordHash, adminDoc.salt)) {
      res.status(401).json({ error: 'Invalid administrator passcode.' });
      return;
    }

    const issued = issueAdminToken();
    res.json({ token: issued.token, expiresAt: issued.expiresAt });
  });

  // ---------------------------------------------------------------------------
  // DATASET LABELS & TAXONOMY
  // ---------------------------------------------------------------------------
  app.get('/api/dataset/taxonomy', (_req: Request, res: Response) => {
    res.json({ categories: DATASET_CATEGORY_META });
  });

  app.get('/api/dataset/labels', async (req: Request, res: Response) => {
    const category = sanitizeString(req.query.category, 60);
    const everydayOnly = req.query.everydayOnly === 'true';
    const cols = await mongoManager.getTypedCollections();

    if (!cols) {
      let filtered = INITIAL_ISL_LABELS;
      if (everydayOnly) filtered = filtered.filter((l) => l.isEverydayGesture);
      if (category) filtered = filtered.filter((l) => l.category === category);
      res.json({
        dbConnected: false,
        source: 'seed_taxonomy_readonly',
        labels: filtered.map((item) => ({ ...item, createdAt: '' })),
      });
      return;
    }

    const query: Record<string, unknown> = {};
    if (category) query.category = category;
    if (everydayOnly) query.isEverydayGesture = true;
    const labels = await cols.labels.find(query, { projection: { _id: 0 } }).sort({ category: 1, label: 1 }).toArray();
    res.json({
      dbConnected: true,
      source: 'mongodb',
      labels,
    });
  });

  app.post('/api/dataset/labels', requireAdminAuth, async (req: Request, res: Response) => {
    const cols = await mongoManager.getTypedCollections();
    if (!cols) {
      res.status(503).json({ error: 'MongoDB Atlas is not connected. Cannot create dataset labels.' });
      return;
    }

    const label = sanitizeString(req.body?.label, 80)
      .toUpperCase()
      .replace(/[^A-Z0-9_]/g, '_');
    const category = sanitizeString(req.body?.category, 60) as DatasetCategoryKey;
    const subcategory = sanitizeString(req.body?.subcategory, 80);
    const sampleType = sanitizeString(req.body?.sampleType, 20) as SignSampleType;
    const islGloss = sanitizeString(req.body?.islGloss, 160);
    const englishTranslation = sanitizeString(req.body?.englishTranslation, 240);
    const kannadaTranslation = sanitizeString(req.body?.kannadaTranslation, 240);

    if (!label || !category || !subcategory || !islGloss || !englishTranslation) {
      res.status(400).json({ error: 'label, category, subcategory, islGloss, and englishTranslation are required.' });
      return;
    }
    if (!['alphabets_numbers', 'individual_signs', 'phrases', 'sentences_conversations'].includes(category)) {
      res.status(400).json({ error: 'Invalid ISL dataset category.' });
      return;
    }
    if (!['static', 'dynamic', 'continuous'].includes(sampleType)) {
      res.status(400).json({ error: 'sampleType must be static, dynamic, or continuous.' });
      return;
    }

    const doc: DatasetLabelRecord = {
      label,
      category,
      subcategory,
      sampleType,
      islGloss,
      englishTranslation,
      kannadaTranslation: kannadaTranslation || '',
      isDefaultSeed: false,
      createdAt: new Date().toISOString(),
    };

    try {
      await cols.labels.insertOne(doc);
      res.status(201).json({ label: doc });
    } catch (err) {
      res.status(409).json({ error: `Label "${label}" already exists or failed to insert: ${sanitizeErrorMessage(err)}` });
    }
  });

  app.delete('/api/dataset/labels/:label', requireAdminAuth, async (req: Request, res: Response) => {
    const cols = await mongoManager.getTypedCollections();
    if (!cols) {
      res.status(503).json({ error: 'MongoDB Atlas is not connected.' });
      return;
    }
    const label = sanitizeString(req.params.label, 80);
    const result = await cols.labels.deleteOne({ label });
    if (result.deletedCount === 0) {
      res.status(404).json({ error: 'Label not found.' });
      return;
    }
    res.json({ deleted: true, label });
  });

  // ---------------------------------------------------------------------------
  // DATASET SAMPLES (176-dim Chronological Multimodal Sequences)
  // ---------------------------------------------------------------------------
  app.get('/api/dataset/samples', async (req: Request, res: Response) => {
    const cols = await mongoManager.getTypedCollections();
    if (!cols) {
      res.status(503).json({
        error: 'MongoDB Atlas is not connected. Connect MONGODB_URI to view or record dataset samples.',
        samples: [],
      });
      return;
    }

    const query: Record<string, unknown> = {};
    const category = sanitizeString(req.query.category, 60);
    const sampleType = sanitizeString(req.query.sampleType, 20);
    const label = sanitizeString(req.query.label, 80);
    if (category) query.category = category;
    if (sampleType) query.sampleType = sampleType;
    if (label) query.label = label;

    const samples = await cols.samples
      .find(query, { projection: { _id: 0, frames: 0 } })
      .sort({ createdAt: -1 })
      .limit(200)
      .toArray();

    res.json({ samples });
  });

  app.get('/api/dataset/samples/:sampleId', async (req: Request, res: Response) => {
    const cols = await mongoManager.getTypedCollections();
    if (!cols) {
      res.status(503).json({ error: 'MongoDB Atlas is not connected.' });
      return;
    }
    const sampleId = sanitizeString(req.params.sampleId, 80);
    const sample = await cols.samples.findOne({ sampleId }, { projection: { _id: 0 } });
    if (!sample) {
      res.status(404).json({ error: 'Dataset sample not found.' });
      return;
    }
    res.json({ sample });
  });

  app.post('/api/dataset/samples', async (req: Request, res: Response) => {
    const cols = await mongoManager.getTypedCollections();
    if (!cols) {
      res.status(503).json({
        error: 'MongoDB Atlas is not connected. Cannot persist dataset sample without a live database connection.',
      });
      return;
    }

    const body = req.body || {};
    const label = sanitizeString(body.label, 80);
    const category = sanitizeString(body.category, 60) as DatasetCategoryKey;
    const subcategory = sanitizeString(body.subcategory, 80);
    const sampleType = sanitizeString(body.sampleType, 20) as SignSampleType;
    const islGloss = sanitizeString(body.islGloss, 200);
    const englishTranslation = sanitizeString(body.englishTranslation, 400);
    const kannadaTranslation = sanitizeString(body.kannadaTranslation, 400);
    const rawSignerId = sanitizeString(body.signerCode, 64);
    const source = body.source === 'video_upload' ? 'video_upload' : 'webcam';
    const fps = Number(body.fps);
    const frames = body.frames as MultimodalFrame[];

    if (!label || !category || !islGloss || !englishTranslation || !rawSignerId) {
      res.status(400).json({ error: 'label, category, islGloss, englishTranslation, and anonymized signerCode are required.' });
      return;
    }
    if (!['static', 'dynamic', 'continuous'].includes(sampleType)) {
      res.status(400).json({ error: 'Invalid sampleType.' });
      return;
    }
    if (!Array.isArray(frames) || frames.length === 0 || frames.length > 3000) {
      res.status(400).json({ error: 'frames must be a non-empty chronological array (max 3000 frames).' });
      return;
    }
    if (sampleType !== 'static' && frames.length < 5) {
      res.status(400).json({ error: 'Dynamic and continuous phrase/sentence samples require at least 5 chronological frames.' });
      return;
    }

    let prevTimestamp = -1;
    let leftHandFrames = 0;
    let rightHandFrames = 0;
    let poseFrames = 0;
    let faceFrames = 0;

    for (let i = 0; i < frames.length; i++) {
      const f = frames[i];
      if (!f || typeof f.timestampMs !== 'number' || !Number.isFinite(f.timestampMs) || f.timestampMs < prevTimestamp) {
        res.status(400).json({ error: `Non-chronological or invalid timestamp at frame ${i}.` });
        return;
      }
      prevTimestamp = f.timestampMs;

      const check = validateFeatureVector176(f.featureVector176);
      if (!check.valid) {
        res.status(400).json({ error: `Invalid 176-dim landmark feature at frame ${i}: ${check.error}` });
        return;
      }
      if (f.featureVector176[172] === 1) leftHandFrames++;
      if (f.featureVector176[173] === 1) rightHandFrames++;
      if (f.featureVector176[174] === 1) poseFrames++;
      if (f.featureVector176[175] === 1) faceFrames++;
    }

    if (leftHandFrames === 0 && rightHandFrames === 0) {
      res.status(400).json({
        error: 'Validation failed: at least one hand must be detected across the recording.',
      });
      return;
    }

    // Anonymize signer identifier using keyed SHA-256 prefix so personal identity is never stored
    const signerHash = crypto
      .createHash('sha256')
      .update(`ishara_signer:${rawSignerId.toLowerCase()}`)
      .digest('hex')
      .slice(0, 12);
    const signerCode = `SIGNER_${signerHash.toUpperCase()}`;

    // Content hash prevents duplicate identical recordings
    const contentHash = crypto
      .createHash('sha256')
      .update(
        JSON.stringify({
          label,
          sampleType,
          signerCode,
          firstVec: frames[0].featureVector176,
          lastVec: frames[frames.length - 1].featureVector176,
          count: frames.length,
        })
      )
      .digest('hex');

    const duplicate = await cols.samples.findOne({ contentHash }, { projection: { sampleId: 1 } });
    if (duplicate) {
      res.status(409).json({ error: 'Duplicate sample detected. This recording is already saved in MongoDB.' });
      return;
    }

    const allowedLighting = new Set<LightingCondition>([
      'natural_daylight',
      'indoor_bright',
      'indoor_dim',
      'backlit',
      'mixed_lighting',
    ]);
    const lightingRaw = sanitizeString(body.lightingCondition, 40) as LightingCondition;
    const lightingCondition: LightingCondition = allowedLighting.has(lightingRaw)
      ? lightingRaw
      : 'indoor_bright';

    const videoMetaRaw = body.videoMetadata && typeof body.videoMetadata === 'object' ? body.videoMetadata : null;
    const videoMetadata = videoMetaRaw
      ? {
          filename: sanitizeString(videoMetaRaw.filename, 120) || undefined,
          mimeType: sanitizeString(videoMetaRaw.mimeType, 60) || undefined,
          sizeBytes: Number.isFinite(Number(videoMetaRaw.sizeBytes)) ? Number(videoMetaRaw.sizeBytes) : undefined,
          width: Number.isFinite(Number(videoMetaRaw.width)) ? Number(videoMetaRaw.width) : undefined,
          height: Number.isFinite(Number(videoMetaRaw.height)) ? Number(videoMetaRaw.height) : undefined,
        }
      : undefined;

    const durationMs = Math.max(0, Math.round(frames[frames.length - 1].timestampMs - frames[0].timestampMs));
    const sampleDoc: DatasetSampleRecord = {
      sampleId: `SMP-${crypto.randomUUID().slice(0, 8).toUpperCase()}`,
      label,
      category,
      subcategory: subcategory || 'General',
      sampleType,
      islGloss,
      englishTranslation,
      kannadaTranslation,
      signerCode,
      signerHandedness:
        body.signerHandedness === 'left' || body.signerHandedness === 'ambidextrous'
          ? body.signerHandedness
          : 'right',
      lightingCondition,
      ...(videoMetadata ? { videoMetadata } : {}),
      source,
      fps: Number.isFinite(fps) && fps > 0 ? Math.min(120, Math.round(fps)) : 24,
      durationMs,
      frameCount: frames.length,
      featureDim: FEATURE_DIMENSION,
      presenceSummary: { leftHandFrames, rightHandFrames, poseFrames, faceFrames },
      contentHash,
      frames,
      validated: true,
      createdAt: new Date().toISOString(),
    };

    await cols.samples.insertOne(sampleDoc);
    const { frames: _omitted, ...summary } = sampleDoc;
    res.status(201).json({ sample: summary });
  });

  app.delete('/api/dataset/samples/:sampleId', requireAdminAuth, async (req: Request, res: Response) => {
    const cols = await mongoManager.getTypedCollections();
    if (!cols) {
      res.status(503).json({ error: 'MongoDB Atlas is not connected.' });
      return;
    }
    const sampleId = sanitizeString(req.params.sampleId, 80);
    const result = await cols.samples.deleteOne({ sampleId });
    if (result.deletedCount === 0) {
      res.status(404).json({ error: 'Sample not found.' });
      return;
    }
    res.json({ deleted: true, sampleId });
  });

  app.get('/api/dataset/export', requireAdminAuth, async (_req: Request, res: Response) => {
    const cols = await mongoManager.getTypedCollections();
    if (!cols) {
      res.status(503).json({ error: 'MongoDB Atlas is not connected.' });
      return;
    }
    const samples = await cols.samples.find({}, { projection: { _id: 0 } }).toArray();
    const split = buildSignerIndependentSplit(samples);

    res.setHeader('Content-Type', 'application/json');
    res.setHeader('Content-Disposition', 'attachment; filename="ishara_dataset_training_bundle.json"');
    res.json({
      exportedAt: new Date().toISOString(),
      featureDimension: FEATURE_DIMENSION,
      totalSamples: samples.length,
      leakageDetected: split.leakageDetected,
      warnings: split.warnings,
      signersBySplit: split.signersBySplit,
      counts: {
        train: split.train.length,
        val: split.val.length,
        test: split.test.length,
      },
      splits: {
        train: split.train,
        val: split.val,
        test: split.test,
      },
    });
  });

  // ---------------------------------------------------------------------------
  // RECORDED VIDEO VALIDATION & METADATA (Respects MAX_VIDEO_MB & Retention)
  // ---------------------------------------------------------------------------
  const maxBytes = cfg.maxVideoMb * 1024 * 1024;
  const upload = multer({
    storage: multer.memoryStorage(),
    limits: { fileSize: maxBytes },
  });

  const ALLOWED_VIDEO_MIMES = new Set([
    'video/mp4',
    'video/webm',
    'video/quicktime',
    'video/x-matroska',
    'video/ogg',
  ]);

  app.post('/api/videos/validate-upload', (req: Request, res: Response) => {
    upload.single('video')(req, res, async (multerErr) => {
      if (multerErr) {
        if (multerErr instanceof multer.MulterError && multerErr.code === 'LIMIT_FILE_SIZE') {
          res.status(413).json({ error: `Video exceeds MAX_VIDEO_MB limit of ${cfg.maxVideoMb} MB.` });
          return;
        }
        res.status(400).json({ error: sanitizeErrorMessage(multerErr) });
        return;
      }

      const file = req.file;
      if (!file) {
        res.status(400).json({ error: 'No video file uploaded.' });
        return;
      }

      if (!ALLOWED_VIDEO_MIMES.has(file.mimetype)) {
        res.status(415).json({
          error: `Unsupported video MIME type "${file.mimetype}". Allowed: MP4, WebM, MOV, MKV, OGG.`,
        });
        return;
      }

      // Immediately release buffer after validation; raw video is NOT stored indefinitely
      const uploadId = `VID-${crypto.randomUUID().slice(0, 8).toUpperCase()}`;
      const now = new Date();
      const expiresAt = new Date(now.getTime() + 24 * 60 * 60 * 1000).toISOString();
      const persistedConsent = req.body?.retentionConsent === 'true';

      const record: VideoUploadRecord = {
        uploadId,
        originalName: sanitizeString(file.originalname, 120) || 'uploaded_video',
        mimeType: file.mimetype,
        sizeBytes: file.size,
        durationMs: null,
        frameCount: null,
        processingStatus: 'VALIDATED',
        retentionPolicy: persistedConsent
          ? 'metadata_retained_raw_video_not_stored_on_server'
          : 'ephemeral_processing_only_auto_purge_24h',
        persistedConsent,
        expiresAt,
        createdAt: now.toISOString(),
      };

      const cols = await mongoManager.getTypedCollections();
      if (cols) {
        await cols.uploads.insertOne(record);
      }

      res.json({
        validated: true,
        dbPersisted: Boolean(cols),
        upload: record,
      });
    });
  });

  app.post('/api/videos/:uploadId/extracted', async (req: Request, res: Response) => {
    const cols = await mongoManager.getTypedCollections();
    if (!cols) {
      res.json({ updated: false });
      return;
    }
    const uploadId = sanitizeString(req.params.uploadId, 64);
    const frameCount = Number(req.body?.frameCount);
    const durationMs = Number(req.body?.durationMs);
    await cols.uploads.updateOne(
      { uploadId },
      {
        $set: {
          frameCount: Number.isFinite(frameCount) ? frameCount : null,
          durationMs: Number.isFinite(durationMs) ? durationMs : null,
          processingStatus: 'EXTRACTED',
        },
      }
    );
    res.json({ updated: true });
  });

  // ---------------------------------------------------------------------------
  // INFERENCE & RECOGNITION HISTORY (Never fakes AI predictions)
  // ---------------------------------------------------------------------------
  app.post('/api/recognition/infer', async (req: Request, res: Response) => {
    const frames = req.body?.frames;
    const snapshots = Array.isArray(req.body?.snapshots)
      ? (req.body.snapshots as unknown[]).filter((s): s is string => typeof s === 'string').slice(0, 4)
      : [];
    const nonManual = req.body?.nonManual && typeof req.body.nonManual === 'object' ? req.body.nonManual : {};
    const confidenceThreshold =
      typeof req.body?.confidenceThreshold === 'number' ? req.body.confidenceThreshold : 0.6;

    if (!Array.isArray(frames) || frames.length === 0) {
      res.status(400).json({ error: 'At least one 176-dimensional frame vector is required.' });
      return;
    }

    let leftHandFrames = 0;
    let rightHandFrames = 0;
    let poseFrames = 0;
    let faceFrames = 0;

    for (let i = 0; i < Math.min(frames.length, 300); i++) {
      const check = validateFeatureVector176(frames[i]);
      if (!check.valid) {
        res.status(400).json({ error: `Frame ${i}: ${check.error}` });
        return;
      }
      if (frames[i][172] === 1) leftHandFrames++;
      if (frames[i][173] === 1) rightHandFrames++;
      if (frames[i][174] === 1) poseFrames++;
      if (frames[i][175] === 1) faceFrames++;
    }

    if (cfg.mlServiceUrl) {
      const inspection = await inspectModelsAndMlService();
      if (inspection.mlService.reachable) {
        try {
          const mlRes = await fetch(`${cfg.mlServiceUrl.replace(/\/+$/, '')}/infer/sequence`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ frames, confidence_threshold: confidenceThreshold }),
          });
          if (mlRes.ok) {
            const mlData = (await mlRes.json()) as {
              status: string;
              model_version?: string | null;
              predictions?: Array<{ label: string; confidence: number }>;
            };

            const preds = mlData.predictions || [];
            const validPreds = preds.filter((p) => p.label && p.label !== 'UNKNOWN_SIGN');

            let englishParts: string[] = [];
            let kannadaParts: string[] = [];
            if (validPreds.length > 0) {
              const labelMap = getFastCandidateMap();
              englishParts = validPreds.map((p) => labelMap.get(p.label)?.englishTranslation || p.label);
              kannadaParts = validPreds.map((p) => labelMap.get(p.label)?.kannadaTranslation || '');
            }

            const hasUnknown = preds.some((p) => p.label === 'UNKNOWN_SIGN') || validPreds.length === 0;
            res.json({
              status: validPreds.length > 0 ? 'RECOGNIZED' : 'UNKNOWN_SIGN',
              recognized: validPreds.length > 0,
              engine: 'LOCAL_KERAS_MODEL',
              model_version: mlData.model_version || null,
              predictedGloss: validPreds[0]?.label || null,
              predictions: preds,
              englishText: englishParts.join(' '),
              kannadaText: kannadaParts.filter(Boolean).join(' '),
              confidence: preds.length > 0 ? preds[0].confidence : null,
              message:
                validPreds.length > 0
                  ? `Recognized ${validPreds.map((p) => p.label).join(', ')}`
                  : hasUnknown
                    ? 'Gesture confidence below threshold or unrecognized pattern (UNKNOWN_SIGN).'
                    : 'No gesture recognized in sequence.',
            });
            return;
          }
        } catch {
          // Fall through to Vision or honest status response
        }
      }
    }

    // Real Server-Side Multimodal Vision Recognition (non-blocking cache + direct Gemini call)
    if (snapshots.length > 0 && isGeminiVisionConfigured()) {
      try {
        const candidateMap = getFastCandidateMap();
        const everydaySet = new Set(EVERYDAY_ISL_GESTURES.map((g) => g.label));
        const everydayAndCustom: CandidateEntry[] = [];
        for (const entry of candidateMap.values()) {
          if (everydaySet.has(entry.label) || !entry.label.startsWith('ALPHA_') && !entry.label.startsWith('NUM_')) {
            everydayAndCustom.push(entry);
          }
        }
        const candidateList = everydayAndCustom.slice(0, 35);
        const handPostureSummary = summarizeHandPostureFromFrames(frames as number[][]);

        const visionResult = await recognizeSignWithGemini({
          snapshots,
          landmarkSummary: {
            frameCount: frames.length,
            leftHandFrames,
            rightHandFrames,
            poseFrames,
            faceFrames,
            browRaise: Boolean(nonManual.interrogativeBrowRaise),
            headShake: Boolean(nonManual.headShakeNegationPattern),
            headNod: Boolean(nonManual.headNodDetected),
            handPostureSummary,
          },
          candidateLabels: candidateList,
          confidenceThreshold,
        });

        const matchedLabel = candidateMap.get(visionResult.label);
        const englishText = visionResult.recognized
          ? matchedLabel?.englishTranslation || visionResult.englishWord
          : '';
        const kannadaText = visionResult.recognized
          ? matchedLabel?.kannadaTranslation || visionResult.kannadaMeaning
          : '';

        res.json({
          status: visionResult.recognized ? 'RECOGNIZED' : 'UNKNOWN_SIGN',
          recognized: visionResult.recognized,
          engine: 'GEMINI_MULTIMODAL_VISION',
          model_version: 'gemini-3.5-flash-lite-vision',
          predictedGloss: visionResult.recognized ? visionResult.label : null,
          predictions: [
            {
              label: visionResult.recognized ? visionResult.label : 'UNKNOWN_SIGN',
              confidence: visionResult.confidence,
            },
          ],
          englishText,
          kannadaText,
          confidence: visionResult.confidence,
          visualObservation: visionResult.visualObservation,
          message: visionResult.recognized
            ? `Detected "${englishText}" (${visionResult.label})`
            : visionResult.visualObservation ||
              'Unclear gesture or hand sign confidence below threshold (UNKNOWN_SIGN).',
        });
        return;
      } catch (err) {
        const msg = sanitizeErrorMessage(err);
        const statusCode =
          msg.includes('429') || msg.includes('RESOURCE_EXHAUSTED')
            ? 429
            : msg.includes('403') || msg.includes('PERMISSION_DENIED') || msg.includes('API_KEY_INVALID')
              ? 403
              : 502;
        res.status(statusCode).json({
          error:
            statusCode === 429
              ? 'Vision recognition rate limit reached (429). Please wait a moment and try again.'
              : statusCode === 403
                ? 'Gemini API key check failed (403/400). Please verify your API key in Settings > Secrets.'
                : `Multimodal sign recognition error: ${msg}`,
        });
        return;
      }
    }

    // Never return synthetic or fake AI predictions!
    const fallbackInspection = await inspectModelsAndMlService();
    res.json({
      status: fallbackInspection.models.continuous.status,
      recognized: false,
      model_version: fallbackInspection.models.continuous.version,
      predictions: [],
      englishText: '',
      kannadaText: '',
      confidence: null,
      message:
        'Training data and a trained ISL sequence model are required. Landmarks were validated (176-dim), but inference is disabled until a trained model is loaded.',
    });
  });

  app.get('/api/history', async (req: Request, res: Response) => {
    const cols = await mongoManager.getTypedCollections();
    if (!cols) {
      res.status(503).json({
        error: 'MongoDB Atlas is not connected. Recognition history requires a live ishara_db connection.',
        records: [],
      });
      return;
    }

    const inputType = sanitizeString(req.query.inputType, 40);
    const status = sanitizeString(req.query.status, 40);
    const search = sanitizeString(req.query.q, 100);

    const query: Record<string, unknown> = {};
    if (inputType && inputType !== 'all') query.inputType = inputType;
    if (status && status !== 'all') query.processingStatus = status;
    if (search) {
      const escaped = search.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
      const regex = new RegExp(escaped, 'i');
      query.$or = [
        { sessionId: regex },
        { englishText: regex },
        { kannadaText: regex },
        { recognizedGlosses: regex },
      ];
    }

    const records = await cols.history.find(query, { projection: { _id: 0 } }).sort({ timestamp: -1 }).limit(200).toArray();
    res.json({ records });
  });

  app.post('/api/history', async (req: Request, res: Response) => {
    const cols = await mongoManager.getTypedCollections();
    if (!cols) {
      res.status(503).json({ error: 'MongoDB Atlas is not connected. Cannot save history record.' });
      return;
    }

    const body = req.body || {};
    const record: RecognitionHistoryRecord = {
      sessionId: sanitizeString(body.sessionId, 80) || `SES-${crypto.randomUUID().slice(0, 8).toUpperCase()}`,
      timestamp: new Date().toISOString(),
      inputType:
        body.inputType === 'video_upload' || body.inputType === 'continuous_pipeline'
          ? body.inputType
          : 'webcam',
      recognizedGlosses: Array.isArray(body.recognizedGlosses)
        ? body.recognizedGlosses.map((g: unknown) => sanitizeString(g, 80)).filter(Boolean)
        : [],
      englishText: sanitizeString(body.englishText, 600),
      kannadaText: sanitizeString(body.kannadaText, 600),
      confidence: typeof body.confidence === 'number' && Number.isFinite(body.confidence) ? body.confidence : null,
      processingStatus:
        body.processingStatus === 'RECOGNIZED' ||
        body.processingStatus === 'UNKNOWN_SIGN' ||
        body.processingStatus === 'LANDMARKS_EXTRACTED_ONLY' ||
        body.processingStatus === 'ERROR'
          ? body.processingStatus
          : 'MODEL_NOT_LOADED',
      outputLanguage:
        body.outputLanguage === 'en-IN' || body.outputLanguage === 'kn-IN' ? body.outputLanguage : 'bilingual',
      modelVersion: body.modelVersion ? sanitizeString(body.modelVersion, 80) : null,
      frameCount: Number.isFinite(Number(body.frameCount)) ? Number(body.frameCount) : 0,
      durationMs: Number.isFinite(Number(body.durationMs)) ? Number(body.durationMs) : 0,
      notes: sanitizeString(body.notes, 300),
    };

    await cols.history.insertOne(record);
    res.status(201).json({ record });
  });

  app.delete('/api/history/:sessionId', requireAdminAuth, async (req: Request, res: Response) => {
    const cols = await mongoManager.getTypedCollections();
    if (!cols) {
      res.status(503).json({ error: 'MongoDB Atlas is not connected.' });
      return;
    }
    const sessionId = sanitizeString(req.params.sessionId, 80);
    const result = await cols.history.deleteOne({ sessionId });
    if (result.deletedCount === 0) {
      res.status(404).json({ error: 'History record not found.' });
      return;
    }
    res.json({ deleted: true, sessionId });
  });

  // ---------------------------------------------------------------------------
  // MODEL MANAGEMENT & SIGNER-INDEPENDENT SPLIT EVALUATION
  // ---------------------------------------------------------------------------
  app.get('/api/models', async (_req: Request, res: Response) => {
    const inspection = await inspectModelsAndMlService();
    const cols = await mongoManager.getTypedCollections();
    let versions: ModelVersionRecord[] = [];
    if (cols) {
      versions = await cols.models.find({}, { projection: { _id: 0 } }).sort({ createdAt: -1 }).toArray();
    }
    res.json({
      inspection,
      dbConnected: Boolean(cols),
      versions,
    });
  });

  app.get('/api/models/everyday-readiness', async (_req: Request, res: Response) => {
    const diskCheck = evaluateDiskModelManifest(cfg.islModelPath);
    const inspection = await inspectModelsAndMlService();
    const cols = await mongoManager.getTypedCollections();

    const trainedLabels = new Set<string>(diskCheck.manifest?.labels || []);
    const perClassEval = diskCheck.evaluation?.perClass || {};

    const sampleAgg = new Map<
      string,
      { count: number; signers: Set<string>; lighting: Set<string> }
    >();

    if (cols) {
      const rows = await cols.samples
        .find(
          { label: { $in: EVERYDAY_ISL_GESTURES.map((g) => g.label) } },
          { projection: { _id: 0, label: 1, signerCode: 1, lightingCondition: 1 } }
        )
        .toArray();

      for (const r of rows) {
        const entry = sampleAgg.get(r.label) || {
          count: 0,
          signers: new Set<string>(),
          lighting: new Set<string>(),
        };
        entry.count++;
        if (r.signerCode) entry.signers.add(r.signerCode);
        if (r.lightingCondition) entry.lighting.add(r.lightingCondition);
        sampleAgg.set(r.label, entry);
      }
    }

    const gestures: EverydayGestureStatusItem[] = EVERYDAY_ISL_GESTURES.map((g) => {
      const agg = sampleAgg.get(g.label);
      const classEval = perClassEval[g.label];
      const inModel = diskCheck.status === 'MODEL_READY' && trainedLabels.has(g.label);

      return {
        label: g.label,
        displayName: g.englishTranslation,
        englishTranslation: g.englishTranslation,
        kannadaTranslation: g.kannadaTranslation,
        islGloss: g.islGloss,
        sampleType: g.sampleType,
        recordedSamples: cols ? agg?.count || 0 : null,
        distinctSigners: cols ? agg?.signers.size || 0 : null,
        lightingVariants: agg ? Array.from(agg.lighting) : [],
        modelStatus: inModel ? 'MODEL_READY' : inspection.models.dynamic.status,
        recognizedByModel: Boolean(inModel && (classEval ? classEval.recognized !== false : true)),
        evaluatedAccuracy: typeof classEval?.accuracy === 'number' ? classEval.accuracy : null,
        needsTraining: !inModel,
      };
    });

    res.json({
      dbConnected: Boolean(cols),
      modelStatus: inspection.models.dynamic.status,
      modelVersion: inspection.models.dynamic.version,
      gestures,
    });
  });

  app.post('/api/models/prepare-split', requireAdminAuth, async (req: Request, res: Response) => {
    const cols = await mongoManager.getTypedCollections();
    if (!cols) {
      res.status(503).json({ error: 'MongoDB Atlas is not connected. Cannot inspect dataset split.' });
      return;
    }
    const samples = await cols.samples.find({}, { projection: { _id: 0, frames: 0 } }).toArray();
    const trainRatio = Number(req.body?.trainRatio) || 0.7;
    const valRatio = Number(req.body?.valRatio) || 0.15;
    const testRatio = Math.max(0.05, Number((1 - trainRatio - valRatio).toFixed(2)));

    const split = buildSignerIndependentSplit(samples as DatasetSampleRecord[], {
      train: trainRatio,
      val: valRatio,
      test: testRatio,
    });

    const labelBreakdown: Record<string, { train: number; val: number; test: number }> = {};
    for (const s of split.train) {
      labelBreakdown[s.label] = labelBreakdown[s.label] || { train: 0, val: 0, test: 0 };
      labelBreakdown[s.label].train++;
    }
    for (const s of split.val) {
      labelBreakdown[s.label] = labelBreakdown[s.label] || { train: 0, val: 0, test: 0 };
      labelBreakdown[s.label].val++;
    }
    for (const s of split.test) {
      labelBreakdown[s.label] = labelBreakdown[s.label] || { train: 0, val: 0, test: 0 };
      labelBreakdown[s.label].test++;
    }

    res.json({
      totalSamples: samples.length,
      counts: {
        train: split.train.length,
        val: split.val.length,
        test: split.test.length,
      },
      signersBySplit: split.signersBySplit,
      leakageDetected: split.leakageDetected,
      warnings: split.warnings,
      labelBreakdown,
    });
  });

  app.post('/api/models/register', requireAdminAuth, async (req: Request, res: Response) => {
    const cols = await mongoManager.getTypedCollections();
    if (!cols) {
      res.status(503).json({ error: 'MongoDB Atlas is not connected.' });
      return;
    }

    const version = sanitizeString(req.body?.version, 60);
    const architecture = sanitizeString(req.body?.architecture, 60) as ModelArchitecture;
    if (
      !version ||
      !['BiLSTM_GRU_CTC', 'Temporal_Transformer_CTC', 'Conformer_CTC', 'Multimodal_Seq2Seq_Transformer'].includes(
        architecture
      )
    ) {
      res.status(400).json({ error: 'Valid version and architecture are required.' });
      return;
    }

    const sampleCount = await cols.samples.countDocuments();
    const labelCount = await cols.labels.countDocuments();
    const inspection = await inspectModelsAndMlService();

    // Honest status: never mark MODEL_READY unless disk/ML artifact actually passed compatibility verification
    const actualStatus = inspection.models.continuous.status;

    const record: ModelVersionRecord = {
      version,
      architecture,
      status: actualStatus,
      inputDim: FEATURE_DIMENSION,
      supportedModalities: ['static', 'dynamic', 'continuous'],
      numClasses: labelCount,
      datasetSampleCount: sampleCount,
      trainingConfig: {
        epochs: Math.max(1, Math.min(500, Number(req.body?.epochs) || 80)),
        batchSize: Math.max(1, Math.min(256, Number(req.body?.batchSize) || 16)),
        learningRate: Number(req.body?.learningRate) || 0.0005,
        windowSizeFrames: Math.max(8, Math.min(240, Number(req.body?.windowSizeFrames) || 48)),
        strideFrames: Math.max(1, Math.min(60, Number(req.body?.strideFrames) || 8)),
        signerSplitRatio: { train: 0.7, val: 0.15, test: 0.15 },
        ctcBeamWidth: 10,
      },
      metrics: {
        wordErrorRate: null,
        signErrorRate: null,
        accuracy: null,
        precision: null,
        recall: null,
        inferenceLatencyMs: null,
        confusionMatrix: null,
        confusionLabels: null,
        evaluatedSignerSplit: null,
        evaluatedAt: null,
        notes: 'Awaiting trained weights & signer-independent evaluation run via Python FastAPI / TensorFlow service.',
      },
      artifactPath: process.env.ISL_MODEL_PATH || null,
      compatible: actualStatus === 'MODEL_READY',
      compatibilityMessage: inspection.models.continuous.message,
      createdAt: new Date().toISOString(),
    };

    try {
      await cols.models.insertOne(record);
      res.status(201).json({ modelVersion: record });
    } catch (err) {
      res.status(409).json({ error: `Model version registration conflict: ${sanitizeErrorMessage(err)}` });
    }
  });

  // ---------------------------------------------------------------------------
  // LEARN ISL MODULE (Verified Curriculum + Real Progress Tracking)
  // ---------------------------------------------------------------------------
  app.get('/api/learning/lessons', async (_req: Request, res: Response) => {
    const cols = await mongoManager.getTypedCollections();
    let progress: Record<string, { completed: boolean; practiceCount: number; lastPracticedAt: string }> = {};

    if (cols) {
      const docs = await cols.learning.find({}, { projection: { _id: 0 } }).toArray();
      for (const d of docs) {
        progress[d.lessonId] = {
          completed: d.completed,
          practiceCount: d.practiceCount,
          lastPracticedAt: d.lastPracticedAt,
        };
      }
    }

    res.json({
      dbConnected: Boolean(cols),
      lessons: VERIFIED_ISL_CURRICULUM,
      progress,
    });
  });

  app.post('/api/learning/progress', async (req: Request, res: Response) => {
    const lessonId = sanitizeString(req.body?.lessonId, 80);
    const completed = Boolean(req.body?.completed);
    if (!lessonId) {
      res.status(400).json({ error: 'lessonId is required.' });
      return;
    }

    const cols = await mongoManager.getTypedCollections();
    if (!cols) {
      res.json({ persisted: false, lessonId, completed });
      return;
    }

    const now = new Date().toISOString();
    await cols.learning.updateOne(
      { lessonId },
      {
        $set: { completed, lastPracticedAt: now },
        $inc: { practiceCount: 1 },
        $setOnInsert: { lessonId },
      },
      { upsert: true }
    );
    res.json({ persisted: true, lessonId, completed });
  });

  // ---------------------------------------------------------------------------
  // VITE / STATIC SERVING
  // ---------------------------------------------------------------------------
  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req: Request, res: Response) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  // Attempt initial non-blocking DB connection on startup
  mongoManager.connectIfConfigured().catch(() => {});

  app.listen(cfg.port, '0.0.0.0', () => {
    console.log(`ISHARA server running on http://0.0.0.0:${cfg.port}`);
  });
}

createServer().catch((err) => {
  console.error('Failed to start ISHARA server:', err);
  process.exit(1);
});
