export type ModelStatus =
  | 'MODEL_NOT_LOADED'
  | 'MODEL_INCOMPATIBLE'
  | 'MODEL_READY'
  | 'MODEL_ERROR';

export type MongoConnectionStatus =
  | 'CONNECTED'
  | 'DISCONNECTED'
  | 'UNCONFIGURED'
  | 'ERROR';

export type SignSampleType = 'static' | 'dynamic' | 'continuous';

export type DatasetCategoryKey =
  | 'alphabets_numbers'
  | 'individual_signs'
  | 'phrases'
  | 'sentences_conversations';

export type ModelArchitecture =
  | 'BiLSTM_GRU_CTC'
  | 'Temporal_Transformer_CTC'
  | 'Conformer_CTC'
  | 'Multimodal_Seq2Seq_Transformer';

export interface LandmarkPoint {
  x: number;
  y: number;
  z: number;
  visibility?: number;
}

export interface MultimodalFrame {
  frameIndex: number;
  timestampMs: number;
  featureVector176: number[];
  presenceMask: [number, number, number, number]; // [leftHand, rightHand, pose, face]
  leftHandDetected: boolean;
  rightHandDetected: boolean;
  poseDetected: boolean;
  faceDetected: boolean;
}

export type LightingCondition =
  | 'natural_daylight'
  | 'indoor_bright'
  | 'indoor_dim'
  | 'backlit'
  | 'mixed_lighting';

export interface DatasetLabelRecord {
  _id?: string;
  label: string;
  category: DatasetCategoryKey;
  subcategory: string;
  sampleType: SignSampleType;
  islGloss: string;
  englishTranslation: string;
  kannadaTranslation: string;
  isEverydayGesture?: boolean;
  isDefaultSeed?: boolean;
  createdAt: string;
}

export interface DatasetSampleRecord {
  _id?: string;
  sampleId: string;
  label: string;
  category: DatasetCategoryKey;
  subcategory: string;
  sampleType: SignSampleType;
  islGloss: string;
  englishTranslation: string;
  kannadaTranslation: string;
  signerCode: string; // Anonymized signer identifier, never PII
  signerHandedness?: 'right' | 'left' | 'ambidextrous';
  lightingCondition?: LightingCondition;
  videoMetadata?: {
    filename?: string;
    mimeType?: string;
    sizeBytes?: number;
    width?: number;
    height?: number;
  };
  source: 'webcam' | 'video_upload';
  fps: number;
  durationMs: number;
  frameCount: number;
  featureDim: 176;
  presenceSummary: {
    leftHandFrames: number;
    rightHandFrames: number;
    poseFrames: number;
    faceFrames: number;
  };
  contentHash: string;
  frames: MultimodalFrame[];
  validated: boolean;
  createdAt: string;
}

export interface EverydayGestureStatusItem {
  label: string;
  displayName: string;
  englishTranslation: string;
  kannadaTranslation: string;
  islGloss: string;
  sampleType: SignSampleType;
  recordedSamples: number | null;
  distinctSigners: number | null;
  lightingVariants: string[];
  modelStatus: ModelStatus;
  recognizedByModel: boolean;
  evaluatedAccuracy: number | null;
  needsTraining: boolean;
}

export interface RecognitionHistoryRecord {
  _id?: string;
  sessionId: string;
  timestamp: string;
  inputType: 'webcam' | 'video_upload' | 'continuous_pipeline';
  recognizedGlosses: string[];
  englishText: string;
  kannadaText: string;
  confidence: number | null;
  processingStatus:
    | 'MODEL_NOT_LOADED'
    | 'RECOGNIZED'
    | 'UNKNOWN_SIGN'
    | 'LANDMARKS_EXTRACTED_ONLY'
    | 'ERROR';
  outputLanguage: 'en-IN' | 'kn-IN' | 'bilingual';
  modelVersion: string | null;
  frameCount: number;
  durationMs: number;
  notes?: string;
}

export interface VideoUploadRecord {
  _id?: string;
  uploadId: string;
  originalName: string;
  mimeType: string;
  sizeBytes: number;
  durationMs: number | null;
  frameCount: number | null;
  processingStatus: 'VALIDATED' | 'EXTRACTED' | 'REJECTED' | 'PURGED';
  retentionPolicy: string;
  persistedConsent: boolean;
  expiresAt: string;
  createdAt: string;
}

export interface ModelEvaluationMetrics {
  wordErrorRate: number | null;
  signErrorRate: number | null;
  accuracy: number | null;
  precision: number | null;
  recall: number | null;
  inferenceLatencyMs: number | null;
  confusionMatrix: number[][] | null;
  confusionLabels: string[] | null;
  evaluatedSignerSplit: 'signer_independent_test' | null;
  evaluatedAt: string | null;
  notes: string;
}

export interface ModelVersionRecord {
  _id?: string;
  version: string;
  architecture: ModelArchitecture;
  status: ModelStatus;
  inputDim: 176;
  supportedModalities: SignSampleType[];
  numClasses: number;
  datasetSampleCount: number;
  trainingConfig: {
    epochs: number;
    batchSize: number;
    learningRate: number;
    windowSizeFrames: number;
    strideFrames: number;
    signerSplitRatio: { train: number; val: number; test: number };
    ctcBeamWidth?: number;
  };
  metrics: ModelEvaluationMetrics;
  artifactPath: string | null;
  compatible: boolean;
  compatibilityMessage: string;
  createdAt: string;
}

export interface SystemStatusResponse {
  appReady: boolean;
  timestamp: string;
  mongodb: {
    status: MongoConnectionStatus;
    connected: boolean;
    dbName: string;
    message: string;
    collections: string[];
  };
  mlService: {
    configured: boolean;
    reachable: boolean;
    urlConfigured: boolean;
    message: string;
  };
  models: {
    static: { status: ModelStatus; message: string; version: string | null };
    dynamic: { status: ModelStatus; message: string; version: string | null };
    continuous: { status: ModelStatus; message: string; version: string | null };
  };
  visionFallback?: {
    available: boolean;
    model: string;
    message: string;
  };
  config: {
    maxVideoMb: number;
    featureDimension: 176;
    modelPathConfigured: boolean;
    adminAuthRequired: boolean;
    adminClaimed: boolean;
  };
  stats: {
    recognitionSessions: number | null;
    uploadedVideos: number | null;
    datasetSamples: number | null;
    datasetLabels: number | null;
    modelVersions: number | null;
    recentActivity: RecognitionHistoryRecord[];
  };
}

export interface CurriculumLesson {
  id: string;
  title: string;
  category: DatasetCategoryKey;
  subcategory: string;
  sampleType: SignSampleType;
  islGloss: string;
  englishText: string;
  kannadaText: string;
  handConfiguration: string;
  bothHandsRequired: boolean;
  nonManualCues: string;
  steps: string[];
  verifiedSource: string;
}
