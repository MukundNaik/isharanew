import { MongoClient, type Collection, type Db } from 'mongodb';
import { getServerConfig, validateSafeMongoUri } from './config';
import { INITIAL_ISL_LABELS } from './islTaxonomy';
import { sanitizeErrorMessage } from './security';
import type {
  DatasetLabelRecord,
  DatasetSampleRecord,
  ModelVersionRecord,
  MongoConnectionStatus,
  RecognitionHistoryRecord,
  VideoUploadRecord,
} from '../src/types/ishara';

export const REQUIRED_COLLECTIONS = [
  'recognition_history',
  'video_uploads',
  'app_sessions',
  'dataset_samples',
  'dataset_labels',
  'model_versions',
  'learning_progress',
  'admin_auth',
] as const;

export interface AppSessionDoc {
  sessionId: string;
  startedAt: string;
  lastActiveAt: string;
  clientType: string;
}

export interface LearningProgressDoc {
  lessonId: string;
  completed: boolean;
  practiceCount: number;
  lastPracticedAt: string;
}

export interface AdminAuthDoc {
  key: 'primary_admin';
  passwordHash: string;
  salt: string;
  claimedAt: string;
}

class MongoDatabaseManager {
  private client: MongoClient | null = null;
  private db: Db | null = null;
  private status: MongoConnectionStatus = 'UNCONFIGURED';
  private lastMessage = 'MONGODB_URI is not configured in server environment.';
  private connectingPromise: Promise<void> | null = null;
  private initializedIndexes = false;
  private runtimeUri = '';
  private runtimeDbName = '';

  private resolveEffectiveConfig(): { uri: string; dbName: string } {
    const cfg = getServerConfig();
    return {
      uri: this.runtimeUri || cfg.mongodbUri,
      dbName: this.runtimeDbName || cfg.mongodbDbName,
    };
  }

  public async connectWithRuntimeUri(rawUri: string, dbName?: string): Promise<{
    status: MongoConnectionStatus;
    connected: boolean;
    dbName: string;
    message: string;
    collections: string[];
  }> {
    const validated = validateSafeMongoUri(rawUri);
    const targetDbName = (dbName || getServerConfig().mongodbDbName || 'ishara_db').trim() || 'ishara_db';
    if (!validated.valid) {
      return {
        status: 'ERROR',
        connected: false,
        dbName: targetDbName,
        message: validated.error || 'Invalid MongoDB connection string.',
        collections: [],
      };
    }

    this.runtimeUri = validated.normalized;
    this.runtimeDbName = targetDbName;
    this.initializedIndexes = false;
    this.status = 'DISCONNECTED';
    this.db = null;
    if (this.client) {
      await this.client.close().catch(() => {});
      this.client = null;
    }

    return this.getHealthStatus();
  }

  public async connectIfConfigured(): Promise<void> {
    const { uri, dbName } = this.resolveEffectiveConfig();
    if (!uri) {
      this.status = 'UNCONFIGURED';
      this.lastMessage = 'MONGODB_URI is not configured. Add MONGODB_URI to server Secrets to enable MongoDB Atlas.';
      this.db = null;
      return;
    }

    if (this.db && this.status === 'CONNECTED') {
      try {
        await this.db.command({ ping: 1 });
        return;
      } catch (err) {
        this.status = 'DISCONNECTED';
        this.lastMessage = `MongoDB ping failed: ${sanitizeErrorMessage(err)}`;
        this.db = null;
      }
    }

    if (this.connectingPromise) {
      return this.connectingPromise;
    }

    this.connectingPromise = (async () => {
      try {
        if (this.client) {
          await this.client.close().catch(() => {});
        }
        this.client = new MongoClient(uri, {
          serverSelectionTimeoutMS: 5000,
          connectTimeoutMS: 5000,
          maxPoolSize: 10,
        });
        await this.client.connect();
        const db = this.client.db(dbName);
        await db.command({ ping: 1 });
        this.db = db;
        this.status = 'CONNECTED';
        this.lastMessage = `Connected to MongoDB Atlas database "${dbName}".`;

        if (!this.initializedIndexes) {
          await this.ensureCollectionsAndIndexes(db);
          this.initializedIndexes = true;
        }
      } catch (err) {
        this.db = null;
        this.status = 'ERROR';
        this.lastMessage = `MongoDB connection error: ${sanitizeErrorMessage(err)}`;
      } finally {
        this.connectingPromise = null;
      }
    })();

    return this.connectingPromise;
  }

  private async ensureCollectionsAndIndexes(db: Db): Promise<void> {
    const existing = new Set((await db.listCollections().toArray()).map((c) => c.name));
    for (const name of REQUIRED_COLLECTIONS) {
      if (!existing.has(name)) {
        await db.createCollection(name).catch(() => {});
      }
    }

    await Promise.all([
      db.collection('recognition_history').createIndex({ timestamp: -1 }),
      db.collection('recognition_history').createIndex({ sessionId: 1 }, { unique: true }),
      db.collection('recognition_history').createIndex({ inputType: 1, processingStatus: 1 }),
      db.collection('video_uploads').createIndex({ uploadId: 1 }, { unique: true }),
      db.collection('video_uploads').createIndex({ createdAt: -1 }),
      db.collection('app_sessions').createIndex({ sessionId: 1 }, { unique: true }),
      db.collection('dataset_labels').createIndex({ label: 1 }, { unique: true }),
      db.collection('dataset_labels').createIndex({ category: 1, subcategory: 1 }),
      db.collection('dataset_samples').createIndex({ sampleId: 1 }, { unique: true }),
      db.collection('dataset_samples').createIndex({ contentHash: 1 }, { unique: true }),
      db.collection('dataset_samples').createIndex({ label: 1, category: 1, signerCode: 1 }),
      db.collection('model_versions').createIndex({ version: 1 }, { unique: true }),
      db.collection('learning_progress').createIndex({ lessonId: 1 }, { unique: true }),
      db.collection('admin_auth').createIndex({ key: 1 }, { unique: true }),
    ]);

    // Ensure all initial & 17 everyday ISL labels exist without overwriting user-customized labels
    const now = new Date().toISOString();
    const ops = INITIAL_ISL_LABELS.map((item) => ({
      updateOne: {
        filter: { label: item.label },
        update: {
          $setOnInsert: { ...item, createdAt: now },
          ...(item.isEverydayGesture ? { $set: { isEverydayGesture: true } } : {}),
        },
        upsert: true,
      },
    }));
    if (ops.length > 0) {
      await db.collection('dataset_labels').bulkWrite(ops, { ordered: false }).catch(() => {});
    }
  }

  public async getHealthStatus(): Promise<{
    status: MongoConnectionStatus;
    connected: boolean;
    dbName: string;
    message: string;
    collections: string[];
  }> {
    const { dbName } = this.resolveEffectiveConfig();
    await this.connectIfConfigured();

    if (!this.db || this.status !== 'CONNECTED') {
      return {
        status: this.status,
        connected: false,
        dbName,
        message: this.lastMessage,
        collections: [],
      };
    }

    try {
      await this.db.command({ ping: 1 });
      const cols = await this.db.listCollections().toArray();
      return {
        status: 'CONNECTED',
        connected: true,
        dbName,
        message: this.lastMessage,
        collections: cols.map((c) => c.name).sort(),
      };
    } catch (err) {
      this.status = 'DISCONNECTED';
      this.db = null;
      this.lastMessage = `MongoDB ping failed: ${sanitizeErrorMessage(err)}`;
      return {
        status: 'DISCONNECTED',
        connected: false,
        dbName,
        message: this.lastMessage,
        collections: [],
      };
    }
  }

  public getDbOrNull(): Db | null {
    return this.status === 'CONNECTED' ? this.db : null;
  }

  public collection<T extends object>(name: (typeof REQUIRED_COLLECTIONS)[number]): Collection<T> | null {
    const db = this.getDbOrNull();
    return db ? db.collection<T>(name) : null;
  }

  public getTypedCollectionsFast() {
    const db = this.getDbOrNull();
    if (!db) return null;
    return {
      history: db.collection<RecognitionHistoryRecord>('recognition_history'),
      uploads: db.collection<VideoUploadRecord>('video_uploads'),
      sessions: db.collection<AppSessionDoc>('app_sessions'),
      samples: db.collection<DatasetSampleRecord>('dataset_samples'),
      labels: db.collection<DatasetLabelRecord>('dataset_labels'),
      models: db.collection<ModelVersionRecord>('model_versions'),
      learning: db.collection<LearningProgressDoc>('learning_progress'),
      adminAuth: db.collection<AdminAuthDoc>('admin_auth'),
    };
  }

  public async getTypedCollections(): Promise<{
    history: Collection<RecognitionHistoryRecord>;
    uploads: Collection<VideoUploadRecord>;
    sessions: Collection<AppSessionDoc>;
    samples: Collection<DatasetSampleRecord>;
    labels: Collection<DatasetLabelRecord>;
    models: Collection<ModelVersionRecord>;
    learning: Collection<LearningProgressDoc>;
    adminAuth: Collection<AdminAuthDoc>;
  } | null> {
    await this.connectIfConfigured();
    return this.getTypedCollectionsFast();
  }
}

export const mongoManager = new MongoDatabaseManager();
