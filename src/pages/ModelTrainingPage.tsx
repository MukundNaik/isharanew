import React, { useCallback, useEffect, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  FlaskConical,
  GitBranch,
  Lock,
  Plus,
  RefreshCw,
} from 'lucide-react';
import { apiFetch } from '../lib/apiClient';
import type {
  DatasetSampleRecord,
  EverydayGestureStatusItem,
  ModelArchitecture,
  ModelStatus,
  ModelVersionRecord,
  SystemStatusResponse,
} from '../types/ishara';
import { renderModelStatusMeta } from './DashboardPage';

interface ModelTrainingPageProps {
  systemStatus: SystemStatusResponse | null;
  isAdminAuthenticated: boolean;
  onOpenAdminModal: () => void;
  onRefreshStatus: () => void;
}

const ARCHITECTURES: Array<{
  id: ModelArchitecture;
  title: string;
  role: string;
  description: string;
}> = [
  {
    id: 'BiLSTM_GRU_CTC',
    title: 'BiLSTM + GRU Sequence / CTC',
    role: 'Everyday Dynamic & CTC Temporal Model',
    description:
      'Bidirectional LSTM and GRU layers over 176-dim normalized sequences supporting segmented everyday gestures (COME, GO, BYE, THANK YOU) and CTC alignment.',
  },
  {
    id: 'Temporal_Transformer_CTC',
    title: 'Temporal Transformer + CTC',
    role: 'Long-Range Gloss Attention',
    description:
      'Multi-head self-attention encoder capturing long-range coarticulation across multi-sign phrases and continuous clauses.',
  },
  {
    id: 'Conformer_CTC',
    title: 'Conformer-Based Recognition',
    role: 'Local Motion + Global Context',
    description:
      'Combines depthwise temporal convolutions for crisp handshape transitions with Transformer self-attention.',
  },
  {
    id: 'Multimodal_Seq2Seq_Transformer',
    title: 'Multimodal Seq2Seq Transformer',
    role: 'ISL Gloss to English / Kannada',
    description:
      'Encoder-decoder Transformer conditioning on hand, pose, and non-manual facial streams for grammar-aware translation.',
  },
];

interface SplitResult {
  totalSamples: number;
  counts: { train: number; val: number; test: number };
  signersBySplit: { train: string[]; val: string[]; test: string[] };
  leakageDetected: boolean;
  warnings: string[];
  labelBreakdown: Record<string, { train: number; val: number; test: number }>;
}

interface EverydayReadinessResponse {
  dbConnected: boolean;
  modelStatus: ModelStatus;
  modelVersion: string | null;
  gestures: EverydayGestureStatusItem[];
}

interface GestureTestOutcome {
  label: string;
  status: string;
  detail: string;
}

export const ModelTrainingPage: React.FC<ModelTrainingPageProps> = ({
  systemStatus,
  isAdminAuthenticated,
  onOpenAdminModal,
  onRefreshStatus,
}) => {
  const [versions, setVersions] = useState<ModelVersionRecord[]>([]);
  const [everydayReadiness, setEverydayReadiness] = useState<EverydayReadinessResponse | null>(null);
  const [testingLabel, setTestingLabel] = useState<string | null>(null);
  const [gestureTestOutcome, setGestureTestOutcome] = useState<GestureTestOutcome | null>(null);

  const [selectedArch, setSelectedArch] = useState<ModelArchitecture>('BiLSTM_GRU_CTC');
  const [versionName, setVersionName] = useState('ishara-v0.1.0-candidate');
  const [epochs, setEpochs] = useState(80);
  const [batchSize, setBatchSize] = useState(16);
  const [learningRate, setLearningRate] = useState(0.0005);
  const [windowSizeFrames, setWindowSizeFrames] = useState(48);

  const [splitResult, setSplitResult] = useState<SplitResult | null>(null);
  const [loadingSplit, setLoadingSplit] = useState(false);
  const [registering, setRegistering] = useState(false);
  const [message, setMessage] = useState<{ type: 'ok' | 'err'; text: string } | null>(null);

  const loadModels = useCallback(async () => {
    try {
      const [modelsRes, everydayRes] = await Promise.all([
        apiFetch<{ versions: ModelVersionRecord[] }>('/api/models'),
        apiFetch<EverydayReadinessResponse>('/api/models/everyday-readiness'),
      ]);
      setVersions(modelsRes.versions);
      setEverydayReadiness(everydayRes);
    } catch {
      // Handled by system status banner
    }
  }, []);

  useEffect(() => {
    loadModels();
  }, [loadModels]);

  const handleTestRecordedSample = async (gesture: EverydayGestureStatusItem) => {
    setTestingLabel(gesture.label);
    setGestureTestOutcome(null);
    try {
      if (!systemStatus?.mongodb.connected) {
        setGestureTestOutcome({
          label: gesture.label,
          status: gesture.modelStatus,
          detail:
            gesture.modelStatus === 'MODEL_NOT_LOADED'
              ? `MODEL_NOT_LOADED: Connect MongoDB to fetch recorded samples for ${gesture.displayName}, and train/mount a compatible 176-dim model in ISL_MODEL_PATH.`
              : 'Connect MongoDB Atlas to fetch recorded test samples for this gesture.',
        });
        return;
      }

      const listRes = await apiFetch<{ samples: Omit<DatasetSampleRecord, 'frames'>[] }>(
        `/api/dataset/samples?label=${encodeURIComponent(gesture.label)}`
      );
      if (listRes.samples.length === 0) {
        setGestureTestOutcome({
          label: gesture.label,
          status: 'NO_RECORDED_SAMPLES',
          detail: `No recorded samples exist in MongoDB for ${gesture.displayName} (${gesture.label}) yet. Capture samples on the Dataset Collection page first.`,
        });
        return;
      }

      const fullRes = await apiFetch<{ sample: DatasetSampleRecord }>(
        `/api/dataset/samples/${encodeURIComponent(listRes.samples[0].sampleId)}`
      );
      const inferRes = await apiFetch<{
        status: string;
        recognized: boolean;
        predictedGloss?: string | null;
        englishText?: string;
        kannadaText?: string;
        confidence?: number | null;
        message: string;
      }>('/api/recognition/infer', {
        method: 'POST',
        body: JSON.stringify({
          inputType: 'webcam',
          mode: gesture.sampleType === 'static' ? 'static' : 'dynamic',
          frames: fullRes.sample.frames.map((f) => f.featureVector176),
        }),
      });

      const matchSummary =
        inferRes.recognized && inferRes.predictedGloss
          ? `Predicted "${inferRes.predictedGloss}" (${inferRes.englishText || ''}) at ${
              inferRes.confidence !== null && inferRes.confidence !== undefined
                ? `${Math.round(inferRes.confidence * 100)}% confidence`
                : 'evaluated confidence'
            }.`
          : inferRes.message;

      setGestureTestOutcome({
        label: gesture.label,
        status: inferRes.status,
        detail: `Tested against ${fullRes.sample.sampleId} (${fullRes.sample.frameCount} frames): ${matchSummary}`,
      });
    } catch (err) {
      setGestureTestOutcome({
        label: gesture.label,
        status: 'TEST_ERROR',
        detail: err instanceof Error ? err.message : 'Test inference failed.',
      });
    } finally {
      setTestingLabel(null);
    }
  };

  const handlePrepareSplit = async () => {
    if (!isAdminAuthenticated) {
      onOpenAdminModal();
      return;
    }
    setLoadingSplit(true);
    setMessage(null);
    try {
      const res = await apiFetch<SplitResult>('/api/models/prepare-split', {
        method: 'POST',
        body: JSON.stringify({ trainRatio: 0.7, valRatio: 0.15 }),
      });
      setSplitResult(res);
    } catch (err) {
      setMessage({ type: 'err', text: err instanceof Error ? err.message : 'Split preparation failed.' });
    } finally {
      setLoadingSplit(false);
    }
  };

  const handleRegisterModel = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!isAdminAuthenticated) {
      onOpenAdminModal();
      return;
    }
    setRegistering(true);
    setMessage(null);
    try {
      const res = await apiFetch<{ modelVersion: ModelVersionRecord }>('/api/models/register', {
        method: 'POST',
        body: JSON.stringify({
          version: versionName,
          architecture: selectedArch,
          epochs,
          batchSize,
          learningRate,
          windowSizeFrames,
          strideFrames: 8,
        }),
      });
      setMessage({
        type: 'ok',
        text: `Registered ${res.modelVersion.version} (${res.modelVersion.status}). Metrics remain unpopulated until real signer-independent evaluation runs.`,
      });
      await loadModels();
      onRefreshStatus();
    } catch (err) {
      setMessage({ type: 'err', text: err instanceof Error ? err.message : 'Failed to register model version.' });
    } finally {
      setRegistering(false);
    }
  };

  const recognizedEverydayCount =
    everydayReadiness?.gestures.filter((g) => g.recognizedByModel).length ?? 0;
  const needsTrainingCount =
    (everydayReadiness?.gestures.length ?? 17) - recognizedEverydayCount;

  const trainScriptArch =
    selectedArch === 'Temporal_Transformer_CTC' ? 'temporal_transformer' : 'bilstm_gru';

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold text-white">AI Model Training &amp; Evaluation</h1>
          <p className="text-xs text-slate-400 mt-0.5">
            Signer-independent dataset splitting, TensorFlow/Keras temporal sequence models, everyday gesture coverage, and honest evaluation metrics.
          </p>
        </div>

        <button
          type="button"
          onClick={handlePrepareSplit}
          disabled={loadingSplit || !systemStatus?.mongodb.connected}
          className="inline-flex items-center gap-2 rounded-lg bg-gradient-to-r from-indigo-600 to-violet-600 px-4 py-2 text-xs font-semibold text-white hover:from-indigo-500 hover:to-violet-500 disabled:opacity-40 transition-all whitespace-nowrap"
        >
          {isAdminAuthenticated ? <GitBranch className="h-4 w-4" /> : <Lock className="h-4 w-4" />}
          {loadingSplit ? 'Computing Split...' : 'Prepare Signer-Independent Split'}
        </button>
      </div>

      {message && (
        <div
          className={`rounded-xl border px-4 py-3 text-xs flex items-center gap-2 ${
            message.type === 'ok'
              ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-200'
              : 'border-red-500/30 bg-red-500/10 text-red-200'
          }`}
        >
          {message.type === 'ok' ? (
            <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
          ) : (
            <AlertTriangle className="h-4 w-4 shrink-0 text-red-400" />
          )}
          <span>{message.text}</span>
        </div>
      )}

      {/* 17 Everyday ISL Gestures — Readiness & Testing Matrix */}
      <section className="rounded-xl border border-slate-800 bg-[#0D1424] overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-800 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-white">
              17 Everyday ISL Gestures — Training &amp; Recognition Readiness
            </h2>
            <p className="text-xs text-slate-400">
              Honest per-gesture report: distinguishes signs recognized by a trained model from gestures awaiting multi-signer training data.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-3 text-xs font-mono">
            <span className="text-emerald-400">Recognized: {recognizedEverydayCount}/17</span>
            <span className="text-amber-300">Needs Training: {needsTrainingCount}/17</span>
            <button
              type="button"
              onClick={loadModels}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 px-3 py-1.5 text-xs font-sans text-slate-300 hover:bg-slate-800"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Refresh
            </button>
          </div>
        </div>

        {gestureTestOutcome && (
          <div className="mx-5 mt-4 rounded-lg border border-slate-700 bg-[#070B14] px-4 py-3 text-xs flex flex-wrap items-center justify-between gap-2">
            <div>
              <span className="font-mono text-indigo-300">{gestureTestOutcome.label}</span>{' '}
              <span className="font-mono text-amber-300">[{gestureTestOutcome.status}]</span>:{' '}
              <span className="text-slate-200">{gestureTestOutcome.detail}</span>
            </div>
            <button
              type="button"
              onClick={() => setGestureTestOutcome(null)}
              className="text-slate-400 hover:text-white"
            >
              Dismiss
            </button>
          </div>
        )}

        <div className="overflow-x-auto mt-2">
          <table className="w-full text-left text-xs">
            <thead className="bg-[#070B14] text-slate-400 border-b border-slate-800">
              <tr>
                <th className="px-4 py-3 font-medium">Gesture (English / ಕನ್ನಡ)</th>
                <th className="px-4 py-3 font-medium">Type</th>
                <th className="px-4 py-3 font-medium text-right">Samples</th>
                <th className="px-4 py-3 font-medium text-right">Signers / Lighting</th>
                <th className="px-4 py-3 font-medium">Trained Model Status</th>
                <th className="px-4 py-3 font-medium text-right">Test Acc</th>
                <th className="px-4 py-3 font-medium text-right">Verify</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {(everydayReadiness?.gestures || []).map((g) => (
                <tr key={g.label} className="hover:bg-slate-800/30">
                  <td className="px-4 py-2.5">
                    <div className="font-medium text-white">{g.displayName}</div>
                    <div className="text-[11px] text-slate-400">
                      <span className="font-mono text-indigo-300">{g.label}</span> · {g.kannadaTranslation}
                    </div>
                  </td>
                  <td className="px-4 py-2.5 font-mono text-sky-400">{g.sampleType}</td>
                  <td className="px-4 py-2.5 text-right font-mono text-slate-300 tabular-nums">
                    {g.recordedSamples !== null ? g.recordedSamples : '—'}
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono text-slate-300 tabular-nums">
                    {g.distinctSigners !== null
                      ? `${g.distinctSigners} / ${g.lightingVariants.length}`
                      : '—'}
                  </td>
                  <td className="px-4 py-2.5 font-mono">
                    {g.recognizedByModel ? (
                      <span className="text-emerald-400">Recognized by Trained Model</span>
                    ) : (
                      <span className="text-amber-300">Needs Training ({g.modelStatus})</span>
                    )}
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono text-slate-300 tabular-nums">
                    {g.evaluatedAccuracy !== null ? `${(g.evaluatedAccuracy * 100).toFixed(1)}%` : '—'}
                  </td>
                  <td className="px-4 py-2.5 text-right">
                    <button
                      type="button"
                      onClick={() => handleTestRecordedSample(g)}
                      disabled={testingLabel === g.label}
                      className="inline-flex items-center gap-1 rounded border border-slate-700 bg-[#070B14] px-2.5 py-1 text-[11px] text-slate-200 hover:bg-slate-800 disabled:opacity-40"
                    >
                      <FlaskConical className="h-3 w-3 text-indigo-400" />
                      {testingLabel === g.label ? 'Testing...' : 'Test Sample'}
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* 4 Neural Sequence Architectures */}
      <section className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
        {ARCHITECTURES.map((arch) => {
          const active = selectedArch === arch.id;
          return (
            <button
              key={arch.id}
              type="button"
              onClick={() => setSelectedArch(arch.id)}
              className={`text-left rounded-xl border p-4 transition-all ${
                active
                  ? 'border-indigo-500 bg-indigo-600/15'
                  : 'border-slate-800 bg-[#0D1424] hover:border-slate-700'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <Cpu className="h-4 w-4 text-indigo-400" />
                <span className="text-[11px] font-mono text-slate-400">176-dim</span>
              </div>
              <h2 className="mt-3 text-sm font-semibold text-white">{arch.title}</h2>
              <div className="text-xs text-indigo-300 mt-0.5">{arch.role}</div>
              <p className="mt-2 text-xs text-slate-400 leading-relaxed">{arch.description}</p>
            </button>
          );
        })}
      </section>

      {/* Signer-Independent Split Report + Training Config Form */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <div className="rounded-xl border border-slate-800 bg-[#0D1424] p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-white">Signer-Independent Split Inspection</h2>
            <span className="text-xs text-slate-400">Zero signer leakage enforcement</span>
          </div>

          {!splitResult ? (
            <div className="rounded-lg border border-slate-800 bg-[#070B14] p-5 text-xs text-slate-400 space-y-2">
              <p>
                Click <strong className="text-slate-200">Prepare Signer-Independent Split</strong> to partition
                recorded MongoDB <code className="font-mono text-indigo-300">dataset_samples</code> strictly by
                anonymized <code className="font-mono text-indigo-300">signerCode</code> so no signer appears in both
                training and test sets.
              </p>
              {!systemStatus?.mongodb.connected && (
                <p className="text-amber-300">MongoDB Atlas connection required to inspect dataset samples.</p>
              )}
            </div>
          ) : (
            <div className="space-y-4 text-xs">
              <div className="grid grid-cols-3 gap-3">
                <div className="rounded-lg border border-slate-800 bg-[#070B14] p-3">
                  <div className="text-slate-400">Train Split</div>
                  <div className="mt-1 text-lg font-bold font-mono text-white tabular-nums">
                    {splitResult.counts.train}
                  </div>
                  <div className="text-[11px] text-slate-400">
                    {splitResult.signersBySplit.train.length} signer(s)
                  </div>
                </div>
                <div className="rounded-lg border border-slate-800 bg-[#070B14] p-3">
                  <div className="text-slate-400">Validation Split</div>
                  <div className="mt-1 text-lg font-bold font-mono text-white tabular-nums">
                    {splitResult.counts.val}
                  </div>
                  <div className="text-[11px] text-slate-400">
                    {splitResult.signersBySplit.val.length} signer(s)
                  </div>
                </div>
                <div className="rounded-lg border border-slate-800 bg-[#070B14] p-3">
                  <div className="text-slate-400">Test Split</div>
                  <div className="mt-1 text-lg font-bold font-mono text-white tabular-nums">
                    {splitResult.counts.test}
                  </div>
                  <div className="text-[11px] text-slate-400">
                    {splitResult.signersBySplit.test.length} signer(s)
                  </div>
                </div>
              </div>

              <div className="flex items-center gap-2 font-mono">
                <span>Signer Leakage Check:</span>
                <span className={splitResult.leakageDetected ? 'text-red-400' : 'text-emerald-400'}>
                  {splitResult.leakageDetected ? 'LEAKAGE_DETECTED' : 'CLEAN_ZERO_OVERLAP'}
                </span>
              </div>

              {splitResult.warnings.map((w, idx) => (
                <div key={idx} className="rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-amber-200">
                  {w}
                </div>
              ))}
            </div>
          )}
        </div>

        <form onSubmit={handleRegisterModel} className="rounded-xl border border-slate-800 bg-[#0D1424] p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-white">Training Configuration &amp; Version Registry</h2>
            <span className="font-mono text-xs text-indigo-300">{selectedArch}</span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
            <div className="sm:col-span-2">
              <label className="block text-slate-400 mb-1">Model Version Tag</label>
              <input
                type="text"
                value={versionName}
                onChange={(e) => setVersionName(e.target.value)}
                required
                className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-white font-mono"
              />
            </div>
            <div>
              <label className="block text-slate-400 mb-1">Epochs</label>
              <input
                type="number"
                min={1}
                max={500}
                value={epochs}
                onChange={(e) => setEpochs(Number(e.target.value))}
                className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-white font-mono"
              />
            </div>
            <div>
              <label className="block text-slate-400 mb-1">Batch Size</label>
              <input
                type="number"
                min={1}
                max={256}
                value={batchSize}
                onChange={(e) => setBatchSize(Number(e.target.value))}
                className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-white font-mono"
              />
            </div>
            <div>
              <label className="block text-slate-400 mb-1">Learning Rate</label>
              <input
                type="number"
                step="0.0001"
                value={learningRate}
                onChange={(e) => setLearningRate(Number(e.target.value))}
                className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-white font-mono"
              />
            </div>
            <div>
              <label className="block text-slate-400 mb-1">Temporal Window (frames)</label>
              <input
                type="number"
                min={8}
                max={240}
                value={windowSizeFrames}
                onChange={(e) => setWindowSizeFrames(Number(e.target.value))}
                className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-white font-mono"
              />
            </div>
          </div>

          <div className="rounded-lg border border-slate-800 bg-[#070B14] p-3 text-[11px] space-y-1">
            <div className="text-slate-400">
              Train TensorFlow/Keras sequence classifier on exported dataset bundle:
            </div>
            <pre className="font-mono text-sky-300 overflow-x-auto whitespace-pre-wrap break-all">
{`python ml_service/train.py --bundle ishara_dataset_training_bundle.json --arch ${trainScriptArch} --epochs ${epochs} --batch-size ${batchSize} --max-frames ${windowSizeFrames} --output-dir ./models/ishara`}
            </pre>
          </div>

          <button
            type="submit"
            disabled={registering || !systemStatus?.mongodb.connected}
            className="w-full inline-flex items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-40 transition-colors"
          >
            <Plus className="h-3.5 w-3.5" />
            {registering ? 'Registering...' : 'Register Model Configuration in MongoDB'}
          </button>
        </form>
      </div>

      {/* Honest Evaluation Report Table (Never displays invented scores) */}
      <section className="rounded-xl border border-slate-800 bg-[#0D1424] overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-800 flex items-center justify-between">
          <div>
            <h2 className="text-sm font-semibold text-white">Model Versions &amp; Evaluation Metrics</h2>
            <p className="text-xs text-slate-400">
              WER, SER, Accuracy, Precision, Recall, Confusion Matrix, and Latency are populated strictly from real test-split evaluation.
            </p>
          </div>
          <button
            type="button"
            onClick={loadModels}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 px-3 py-1.5 text-xs text-slate-300 hover:bg-slate-800"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Refresh
          </button>
        </div>

        {versions.length === 0 ? (
          <div className="p-6 text-center text-xs text-slate-400">
            No model versions registered in <code className="font-mono text-indigo-300">model_versions</code> yet.
            Metrics will remain unpopulated until real ISL training &amp; evaluation are executed.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-[#070B14] text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="px-4 py-3 font-medium">Version</th>
                  <th className="px-4 py-3 font-medium">Architecture</th>
                  <th className="px-4 py-3 font-medium">Status</th>
                  <th className="px-4 py-3 font-medium text-right">WER</th>
                  <th className="px-4 py-3 font-medium text-right">SER</th>
                  <th className="px-4 py-3 font-medium text-right">Accuracy</th>
                  <th className="px-4 py-3 font-medium text-right">Precision / Recall</th>
                  <th className="px-4 py-3 font-medium text-right">Latency</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 font-mono">
                {versions.map((v) => {
                  const meta = renderModelStatusMeta(v.status);
                  return (
                    <tr key={v.version} className="hover:bg-slate-800/30">
                      <td className="px-4 py-3 text-white">{v.version}</td>
                      <td className="px-4 py-3 text-slate-300">{v.architecture}</td>
                      <td className={`px-4 py-3 ${meta.colorClass}`}>{meta.label}</td>
                      <td className="px-4 py-3 text-right text-slate-300 tabular-nums">
                        {v.metrics.wordErrorRate !== null ? `${(v.metrics.wordErrorRate * 100).toFixed(2)}%` : '—'}
                      </td>
                      <td className="px-4 py-3 text-right text-slate-300 tabular-nums">
                        {v.metrics.signErrorRate !== null ? `${(v.metrics.signErrorRate * 100).toFixed(2)}%` : '—'}
                      </td>
                      <td className="px-4 py-3 text-right text-slate-300 tabular-nums">
                        {v.metrics.accuracy !== null ? `${(v.metrics.accuracy * 100).toFixed(2)}%` : '—'}
                      </td>
                      <td className="px-4 py-3 text-right text-slate-300 tabular-nums">
                        {v.metrics.precision !== null && v.metrics.recall !== null
                          ? `${(v.metrics.precision * 100).toFixed(1)}% / ${(v.metrics.recall * 100).toFixed(1)}%`
                          : '—'}
                      </td>
                      <td className="px-4 py-3 text-right text-slate-300 tabular-nums">
                        {v.metrics.inferenceLatencyMs !== null ? `${v.metrics.inferenceLatencyMs} ms` : '—'}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
};
