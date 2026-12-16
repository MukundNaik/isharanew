import fs from 'fs';
import path from 'path';
import { FEATURE_DIMENSION } from '../src/lib/featureSchema176';
import { getServerConfig } from './config';
import type { ModelStatus, SignSampleType } from '../src/types/ishara';

export interface ModalityReadiness {
  status: ModelStatus;
  message: string;
  version: string | null;
}

export interface ModelInspectionResult {
  mlService: {
    configured: boolean;
    reachable: boolean;
    urlConfigured: boolean;
    message: string;
  };
  models: {
    static: ModalityReadiness;
    dynamic: ModalityReadiness;
    continuous: ModalityReadiness;
  };
}

interface DiskModelManifest {
  version?: string;
  architecture?: string;
  inputDim?: number;
  modalities?: SignSampleType[];
  labels?: string[];
  weightsFile?: string;
}

export interface DiskEvaluationReport {
  overallAccuracy?: number;
  inferenceLatencyMs?: number;
  perClass?: Record<
    string,
    { testSamples?: number; correct?: number; accuracy?: number | null; recognized?: boolean }
  >;
}

export function evaluateDiskModelManifest(modelDirOrFile: string): {
  status: ModelStatus;
  message: string;
  manifest: DiskModelManifest | null;
  evaluation: DiskEvaluationReport | null;
} {
  if (!fs.existsSync(modelDirOrFile)) {
    return {
      status: 'MODEL_NOT_LOADED',
      message: `No trained ISL model artifact found at ISL_MODEL_PATH (${path.basename(modelDirOrFile)}). Training data and a trained sequence model are required.`,
      manifest: null,
      evaluation: null,
    };
  }

  try {
    const stat = fs.statSync(modelDirOrFile);
    const manifestPath = stat.isDirectory()
      ? path.join(modelDirOrFile, 'model_manifest.json')
      : `${modelDirOrFile}.manifest.json`;

    if (!fs.existsSync(manifestPath)) {
      return {
        status: 'MODEL_INCOMPATIBLE',
        message: 'Model artifact directory exists but lacks model_manifest.json verifying 176-dim multimodal compatibility.',
        manifest: null,
        evaluation: null,
      };
    }

    const raw = fs.readFileSync(manifestPath, 'utf8');
    const manifest = JSON.parse(raw) as DiskModelManifest;

    if (manifest.inputDim !== FEATURE_DIMENSION) {
      return {
        status: 'MODEL_INCOMPATIBLE',
        message: `Model inputDim=${String(manifest.inputDim)} is incompatible with ISHARA ${FEATURE_DIMENSION}-dim feature pipeline.`,
        manifest,
        evaluation: null,
      };
    }

    if (!Array.isArray(manifest.labels) || manifest.labels.length === 0) {
      return {
        status: 'MODEL_INCOMPATIBLE',
        message: 'Model manifest contains no class labels.',
        manifest,
        evaluation: null,
      };
    }

    if (stat.isDirectory() && manifest.weightsFile) {
      const weightsPath = path.resolve(modelDirOrFile, manifest.weightsFile);
      if (!weightsPath.startsWith(path.resolve(modelDirOrFile) + path.sep) || !fs.existsSync(weightsPath)) {
        return {
          status: 'MODEL_ERROR',
          message: 'Model manifest references a missing weights file.',
          manifest,
          evaluation: null,
        };
      }
    }

    let evaluation: DiskEvaluationReport | null = null;
    if (stat.isDirectory()) {
      const evalPath = path.join(modelDirOrFile, 'evaluation_report.json');
      if (fs.existsSync(evalPath)) {
        try {
          evaluation = JSON.parse(fs.readFileSync(evalPath, 'utf8')) as DiskEvaluationReport;
        } catch {
          evaluation = null;
        }
      }
    }

    return {
      status: 'MODEL_READY',
      message: `Loaded model ${manifest.version || 'unversioned'} (${manifest.architecture || 'unknown'}) with ${manifest.labels.length} ISL classes.`,
      manifest,
      evaluation,
    };
  } catch {
    return {
      status: 'MODEL_ERROR',
      message: 'Failed to parse model manifest at ISL_MODEL_PATH.',
      manifest: null,
      evaluation: null,
    };
  }
}

export async function inspectModelsAndMlService(): Promise<ModelInspectionResult> {
  const cfg = getServerConfig();
  const mlConfigured = Boolean(cfg.mlServiceUrl);
  let mlReachable = false;
  let mlMessage = mlConfigured
    ? 'FastAPI ML service URL configured; checking health...'
    : 'ML_SERVICE_URL not configured. Using local model artifact inspection only.';

  if (mlConfigured) {
    try {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 2000);
      const res = await fetch(`${cfg.mlServiceUrl.replace(/\/+$/, '')}/health`, {
        signal: controller.signal,
      });
      clearTimeout(timer);
      if (res.ok) {
        mlReachable = true;
        mlMessage = 'Python FastAPI ML service is reachable.';
      } else {
        mlMessage = `FastAPI ML service responded with HTTP ${res.status}.`;
      }
    } catch {
      mlMessage = 'FastAPI ML service is configured but unreachable.';
    }
  }

  const diskCheck = evaluateDiskModelManifest(cfg.islModelPath);
  const supported = new Set<SignSampleType>(diskCheck.manifest?.modalities || []);

  const buildModality = (modality: SignSampleType): ModalityReadiness => {
    if (diskCheck.status !== 'MODEL_READY') {
      return {
        status: diskCheck.status,
        message: diskCheck.message,
        version: diskCheck.manifest?.version || null,
      };
    }
    if (supported.size > 0 && !supported.has(modality)) {
      return {
        status: 'MODEL_NOT_LOADED',
        message: `Loaded model does not cover "${modality}" modality.`,
        version: diskCheck.manifest?.version || null,
      };
    }
    return {
      status: 'MODEL_READY',
      message: diskCheck.message,
      version: diskCheck.manifest?.version || null,
    };
  };

  return {
    mlService: {
      configured: mlConfigured,
      reachable: mlReachable,
      urlConfigured: mlConfigured,
      message: mlMessage,
    },
    models: {
      static: buildModality('static'),
      dynamic: buildModality('dynamic'),
      continuous: buildModality('continuous'),
    },
  };
}
