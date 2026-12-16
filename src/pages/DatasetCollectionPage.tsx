import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  Download,
  Eye,
  HelpCircle,
  Lock,
  Plus,
  Square,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import { apiFetch } from '../lib/apiClient';
import { drawMultimodalOverlay, mediapipeEngine } from '../lib/mediapipeEngine';
import type {
  DatasetCategoryKey,
  DatasetLabelRecord,
  DatasetSampleRecord,
  LightingCondition,
  MultimodalFrame,
  SignSampleType,
  SystemStatusResponse,
} from '../types/ishara';

interface DatasetCollectionPageProps {
  systemStatus: SystemStatusResponse | null;
  isAdminAuthenticated: boolean;
  onOpenAdminModal: () => void;
  onRefreshStatus: () => void;
}

type CategoryFilterKey = 'everyday' | DatasetCategoryKey;

const CATEGORY_TABS: Array<{ key: CategoryFilterKey; shortLabel: string }> = [
  { key: 'everyday', shortLabel: 'Everyday Gestures (17)' },
  { key: 'alphabets_numbers', shortLabel: 'A. Alphabets & Numbers' },
  { key: 'individual_signs', shortLabel: 'B. Individual Signs' },
  { key: 'phrases', shortLabel: 'C. Phrases' },
  { key: 'sentences_conversations', shortLabel: 'D. Sentences & Conversations' },
];

const LIGHTING_OPTIONS: Array<{ value: LightingCondition; label: string }> = [
  { value: 'natural_daylight', label: 'Natural Daylight' },
  { value: 'indoor_bright', label: 'Indoor Bright' },
  { value: 'indoor_dim', label: 'Indoor Dim' },
  { value: 'backlit', label: 'Backlit / Window Behind' },
  { value: 'mixed_lighting', label: 'Mixed Lighting' },
];

export const DatasetCollectionPage: React.FC<DatasetCollectionPageProps> = ({
  systemStatus,
  isAdminAuthenticated,
  onOpenAdminModal,
  onRefreshStatus,
}) => {
  const [activeCategory, setActiveCategory] = useState<CategoryFilterKey>('everyday');
  const [labels, setLabels] = useState<DatasetLabelRecord[]>([]);
  const [labelsSource, setLabelsSource] = useState<string>('loading');
  const [samples, setSamples] = useState<Omit<DatasetSampleRecord, 'frames'>[]>([]);
  const [selectedLabel, setSelectedLabel] = useState<DatasetLabelRecord | null>(null);
  const [filterBySelectedLabel, setFilterBySelectedLabel] = useState<boolean>(false);

  // Recording / Annotation state
  const [captureSource, setCaptureSource] = useState<'webcam' | 'video_upload'>('webcam');
  const [signerCode, setSignerCode] = useState('SIGNER_01');
  const [signerHandedness, setSignerHandedness] = useState<'right' | 'left' | 'ambidextrous'>('right');
  const [lightingCondition, setLightingCondition] = useState<LightingCondition>('indoor_bright');
  const [videoMetadata, setVideoMetadata] = useState<DatasetSampleRecord['videoMetadata'] | undefined>(undefined);
  const [customGloss, setCustomGloss] = useState('');
  const [customEnglish, setCustomEnglish] = useState('');
  const [customKannada, setCustomKannada] = useState('');

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const extractVidRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);
  const recordingRef = useRef(false);
  const capturedRef = useRef<MultimodalFrame[]>([]);
  const frameIdxRef = useRef(0);

  const [cameraReady, setCameraReady] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [capturedFrames, setCapturedFrames] = useState<MultimodalFrame[]>([]);
  const [saving, setSaving] = useState(false);
  const [feedback, setFeedback] = useState<{ type: 'ok' | 'err'; text: string } | null>(null);
  const [showPoseTip, setShowPoseTip] = useState(false);

  // Review Sample modal
  const [reviewSample, setReviewSample] = useState<DatasetSampleRecord | null>(null);
  const [loadingReview, setLoadingReview] = useState(false);

  // Admin: New label modal/form
  const [showAddLabel, setShowAddLabel] = useState(false);
  const [newLabelForm, setNewLabelForm] = useState({
    label: '',
    subcategory: '',
    sampleType: 'dynamic' as SignSampleType,
    islGloss: '',
    englishTranslation: '',
    kannadaTranslation: '',
  });

  const loadData = useCallback(async () => {
    try {
      const labelUrl =
        activeCategory === 'everyday'
          ? '/api/dataset/labels?everydayOnly=true'
          : `/api/dataset/labels?category=${activeCategory}`;
      const labelRes = await apiFetch<{ source: string; labels: DatasetLabelRecord[] }>(labelUrl);
      setLabels(labelRes.labels);
      setLabelsSource(labelRes.source);
      if (labelRes.labels.length > 0) {
        const keepCurrent = selectedLabel && labelRes.labels.find((l) => l.label === selectedLabel.label);
        const chosen = keepCurrent || labelRes.labels[0];
        setSelectedLabel(chosen);
        setCustomGloss(chosen.islGloss);
        setCustomEnglish(chosen.englishTranslation);
        setCustomKannada(chosen.kannadaTranslation);
      } else {
        setSelectedLabel(null);
      }

      if (systemStatus?.mongodb.connected) {
        const sampleUrl =
          activeCategory === 'everyday'
            ? '/api/dataset/samples'
            : `/api/dataset/samples?category=${activeCategory}`;
        const sampleRes = await apiFetch<{ samples: Omit<DatasetSampleRecord, 'frames'>[] }>(sampleUrl);
        if (activeCategory === 'everyday') {
          const everydaySet = new Set(labelRes.labels.map((l) => l.label));
          setSamples(sampleRes.samples.filter((s) => everydaySet.has(s.label)));
        } else {
          setSamples(sampleRes.samples);
        }
      } else {
        setSamples([]);
      }
    } catch (err) {
      setFeedback({ type: 'err', text: err instanceof Error ? err.message : 'Failed to load dataset labels.' });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeCategory, systemStatus?.mongodb.connected]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const stopWebcam = useCallback(() => {
    if (rafRef.current) cancelAnimationFrame(rafRef.current);
    rafRef.current = null;
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    setCameraReady(false);
    setIsRecording(false);
    recordingRef.current = false;
  }, []);

  useEffect(() => {
    return () => stopWebcam();
  }, [stopWebcam]);

  const startCaptureCamera = async () => {
    setFeedback(null);
    stopWebcam();
    try {
      const init = await mediapipeEngine.initialize();
      if (!init.ready) throw new Error(init.error || 'MediaPipe initialization failed.');
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setCameraReady(true);

      const loop = () => {
        const v = videoRef.current;
        const c = canvasRef.current;
        if (!v || !c || !streamRef.current) return;
        if (v.readyState >= 2) {
          if (c.width !== v.videoWidth || c.height !== v.videoHeight) {
            c.width = v.videoWidth || 640;
            c.height = v.videoHeight || 480;
          }
          const det = mediapipeEngine.detectFrame(v, performance.now(), frameIdxRef.current++);
          drawMultimodalOverlay(c, det, { mirrored: true });
          if (recordingRef.current) {
            capturedRef.current.push(det.frame);
            if (capturedRef.current.length % 3 === 0) {
              setCapturedFrames([...capturedRef.current]);
            }
          }
        }
        rafRef.current = requestAnimationFrame(loop);
      };
      rafRef.current = requestAnimationFrame(loop);
    } catch (err) {
      setFeedback({ type: 'err', text: err instanceof Error ? err.message : 'Unable to start webcam.' });
    }
  };

  const handleToggleRecording = () => {
    if (!isRecording) {
      capturedRef.current = [];
      frameIdxRef.current = 0;
      setVideoMetadata(undefined);
      setCapturedFrames([]);
      recordingRef.current = true;
      setIsRecording(true);
    } else {
      recordingRef.current = false;
      setIsRecording(false);
      setCapturedFrames([...capturedRef.current]);
    }
  };

  const handleDatasetVideoUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file || !extractVidRef.current) return;
    setFeedback(null);
    const maxMb = systemStatus?.config.maxVideoMb ?? 50;
    if (file.size > maxMb * 1024 * 1024) {
      setFeedback({ type: 'err', text: `File exceeds MAX_VIDEO_MB (${maxMb} MB).` });
      return;
    }

    const url = URL.createObjectURL(file);
    try {
      const init = await mediapipeEngine.initialize();
      if (!init.ready) throw new Error(init.error || 'MediaPipe failed.');

      const vid = extractVidRef.current;
      vid.src = url;
      await new Promise<void>((res, rej) => {
        vid.onloadedmetadata = () => res();
        vid.onerror = () => rej(new Error('Invalid video file.'));
      });

      setVideoMetadata({
        filename: file.name,
        mimeType: file.type || 'video/mp4',
        sizeBytes: file.size,
        width: vid.videoWidth || undefined,
        height: vid.videoHeight || undefined,
      });

      const fps = 15;
      const steps = Math.max(1, Math.floor(vid.duration * fps));
      const frames: MultimodalFrame[] = [];
      let prevTs = -1;
      for (let i = 0; i < Math.min(steps, 600); i++) {
        vid.currentTime = Math.min(vid.duration - 0.01, i / fps);
        await new Promise<void>((r) => vid.addEventListener('seeked', () => r(), { once: true }));
        let ts = Math.round((i / fps) * 1000) + 1;
        if (ts <= prevTs) ts = prevTs + 1;
        prevTs = ts;
        const det = mediapipeEngine.detectFrame(vid, ts, i);
        frames.push(det.frame);
      }
      setCapturedFrames(frames);
      setFeedback({
        type: 'ok',
        text: `Extracted ${frames.length} chronological frames from ${file.name} (${vid.videoWidth}×${vid.videoHeight}).`,
      });
    } catch (err) {
      setFeedback({ type: 'err', text: err instanceof Error ? err.message : 'Video extraction failed.' });
    } finally {
      URL.revokeObjectURL(url);
    }
  };

  const handleSaveSample = async () => {
    if (!selectedLabel) return;
    setFeedback(null);
    setSaving(true);
    try {
      const res = await apiFetch<{ sample: Omit<DatasetSampleRecord, 'frames'> }>('/api/dataset/samples', {
        method: 'POST',
        body: JSON.stringify({
          label: selectedLabel.label,
          category: selectedLabel.category,
          subcategory: selectedLabel.subcategory,
          sampleType: selectedLabel.sampleType,
          islGloss: customGloss || selectedLabel.islGloss,
          englishTranslation: customEnglish || selectedLabel.englishTranslation,
          kannadaTranslation: customKannada || selectedLabel.kannadaTranslation,
          signerCode,
          signerHandedness,
          lightingCondition,
          ...(captureSource === 'video_upload' && videoMetadata ? { videoMetadata } : {}),
          source: captureSource,
          fps: captureSource === 'video_upload' ? 15 : 24,
          frames: capturedFrames,
        }),
      });
      setFeedback({
        type: 'ok',
        text: `Saved ${res.sample.sampleId} (${res.sample.frameCount} frames, ${res.sample.lightingCondition}) to MongoDB dataset_samples.`,
      });
      setCapturedFrames([]);
      setVideoMetadata(undefined);
      await loadData();
      onRefreshStatus();
    } catch (err) {
      setFeedback({ type: 'err', text: err instanceof Error ? err.message : 'Failed to save sample.' });
    } finally {
      setSaving(false);
    }
  };

  const handleCreateLabel = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!isAdminAuthenticated) {
      onOpenAdminModal();
      return;
    }
    const targetCategory: DatasetCategoryKey =
      activeCategory === 'everyday' ? 'individual_signs' : activeCategory;
    try {
      await apiFetch('/api/dataset/labels', {
        method: 'POST',
        body: JSON.stringify({
          ...newLabelForm,
          category: targetCategory,
        }),
      });
      setShowAddLabel(false);
      setNewLabelForm({
        label: '',
        subcategory: '',
        sampleType: 'dynamic',
        islGloss: '',
        englishTranslation: '',
        kannadaTranslation: '',
      });
      await loadData();
      onRefreshStatus();
    } catch (err) {
      setFeedback({ type: 'err', text: err instanceof Error ? err.message : 'Failed to add label.' });
    }
  };

  const handleReviewSample = async (sampleId: string) => {
    setLoadingReview(true);
    try {
      const res = await apiFetch<{ sample: DatasetSampleRecord }>(
        `/api/dataset/samples/${encodeURIComponent(sampleId)}`
      );
      setReviewSample(res.sample);
    } catch (err) {
      setFeedback({ type: 'err', text: err instanceof Error ? err.message : 'Failed to load sample details.' });
    } finally {
      setLoadingReview(false);
    }
  };

  const handleDeleteSample = async (sampleId: string) => {
    if (!isAdminAuthenticated) {
      onOpenAdminModal();
      return;
    }
    try {
      await apiFetch(`/api/dataset/samples/${encodeURIComponent(sampleId)}`, { method: 'DELETE' });
      if (reviewSample?.sampleId === sampleId) setReviewSample(null);
      await loadData();
      onRefreshStatus();
    } catch (err) {
      setFeedback({ type: 'err', text: err instanceof Error ? err.message : 'Delete failed.' });
    }
  };

  const handleExportDataset = async () => {
    if (!isAdminAuthenticated) {
      onOpenAdminModal();
      return;
    }
    try {
      const bundle = await apiFetch<Record<string, unknown>>('/api/dataset/export');
      const blob = new Blob([JSON.stringify(bundle, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'ishara_dataset_training_bundle.json';
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setFeedback({ type: 'err', text: err instanceof Error ? err.message : 'Export failed.' });
    }
  };

  const sampleCountsByLabel = useMemo(() => {
    const counts = new Map<string, number>();
    for (const s of samples) {
      counts.set(s.label, (counts.get(s.label) || 0) + 1);
    }
    return counts;
  }, [samples]);

  const displayedSamples = useMemo(() => {
    if (!filterBySelectedLabel || !selectedLabel) return samples;
    return samples.filter((s) => s.label === selectedLabel.label);
  }, [samples, filterBySelectedLabel, selectedLabel]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold text-white">Complete ISL Dataset Collection</h1>
          <p className="text-xs text-slate-400 mt-0.5">
            Multi-signer, multi-lighting 176-dim chronological capture across Everyday ISL gestures, alphabets, phrases, and continuous sentences.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={() => setShowPoseTip((s) => !s)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-[#0D1424] px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800 transition-colors whitespace-nowrap"
          >
            <HelpCircle className="h-3.5 w-3.5 text-sky-400" />
            {showPoseTip ? 'Hide Pose Guide' : 'Pose Guide'}
          </button>
          <button
            type="button"
            onClick={() => (isAdminAuthenticated ? setShowAddLabel((s) => !s) : onOpenAdminModal())}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-[#0D1424] px-3.5 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800 transition-colors whitespace-nowrap"
          >
            {isAdminAuthenticated ? <Plus className="h-3.5 w-3.5" /> : <Lock className="h-3.5 w-3.5 text-amber-400" />}
            Add Gesture Label
          </button>
          <button
            type="button"
            onClick={handleExportDataset}
            className="inline-flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-indigo-600 to-violet-600 px-3.5 py-2 text-xs font-semibold text-white hover:from-indigo-500 hover:to-violet-500 transition-all whitespace-nowrap"
          >
            <Download className="h-3.5 w-3.5" />
            Export Training Bundle
          </button>
        </div>
      </div>

      {showPoseTip && (
        <section className="rounded-xl border border-sky-500/30 bg-[#0D1424] p-4 grid grid-cols-1 md:grid-cols-12 gap-4 items-center">
          <div className="md:col-span-5 overflow-hidden rounded-lg border border-slate-800 bg-[#070B14]">
            <img
              src="/src/assets/images/ishara_camera_pose_guide_1797440569083.jpg"
              alt="Recommended waist-up webcam framing and hand posture for collecting ISL samples"
              className="w-full h-auto object-cover"
            />
          </div>
          <div className="md:col-span-7 space-y-2 text-xs text-slate-300">
            <h2 className="text-sm font-semibold text-white">Recording Quality Checklist</h2>
            <p className="text-slate-400">
              Collect multiple examples per gesture across different signers (<code className="font-mono text-indigo-300">SIGNER_01</code>,{' '}
              <code className="font-mono text-indigo-300">SIGNER_02</code>, ...) and varied lighting settings so the trained sequence model generalizes well.
            </p>
            <ul className="space-y-1 text-slate-300">
              <li>• Keep waist-to-head and both hands comfortably inside the frame (~70 cm from lens).</li>
              <li>• Start and end each dynamic gesture (<code className="font-mono text-sky-300">COME</code>, <code className="font-mono text-sky-300">GO</code>, <code className="font-mono text-sky-300">THANK_YOU</code>) with a clear neutral pose.</li>
            </ul>
          </div>
        </section>
      )}

      {/* Category Switcher */}
      <div className="flex flex-wrap items-center gap-1.5 rounded-xl border border-slate-800 bg-[#0D1424] p-1.5">
        {CATEGORY_TABS.map((tab) => (
          <button
            key={tab.key}
            type="button"
            onClick={() => setActiveCategory(tab.key)}
            className={`px-3.5 py-2 rounded-lg text-xs font-medium transition-colors whitespace-nowrap ${
              activeCategory === tab.key
                ? 'bg-indigo-600 text-white'
                : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/50'
            }`}
          >
            {tab.shortLabel}
          </button>
        ))}
      </div>

      {feedback && (
        <div
          className={`rounded-xl border px-4 py-3 text-xs flex items-center gap-2 ${
            feedback.type === 'ok'
              ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-200'
              : 'border-red-500/30 bg-red-500/10 text-red-200'
          }`}
        >
          {feedback.type === 'ok' ? (
            <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
          ) : (
            <AlertTriangle className="h-4 w-4 shrink-0 text-red-400" />
          )}
          <span>{feedback.text}</span>
        </div>
      )}

      {showAddLabel && (
        <form
          onSubmit={handleCreateLabel}
          className="rounded-xl border border-indigo-500/30 bg-[#0D1424] p-5 grid grid-cols-1 md:grid-cols-3 gap-4"
        >
          <input
            type="text"
            placeholder="Label ID (e.g. PHRASE_THANK_YOU)"
            value={newLabelForm.label}
            onChange={(e) => setNewLabelForm({ ...newLabelForm, label: e.target.value })}
            required
            className="rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-xs text-white"
          />
          <input
            type="text"
            placeholder="Subcategory (e.g. Greetings)"
            value={newLabelForm.subcategory}
            onChange={(e) => setNewLabelForm({ ...newLabelForm, subcategory: e.target.value })}
            required
            className="rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-xs text-white"
          />
          <select
            value={newLabelForm.sampleType}
            onChange={(e) => setNewLabelForm({ ...newLabelForm, sampleType: e.target.value as SignSampleType })}
            className="rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-xs text-white"
          >
            <option value="static">Static Hold</option>
            <option value="dynamic">Dynamic Sign</option>
            <option value="continuous">Continuous Phrase / Sentence</option>
          </select>
          <input
            type="text"
            placeholder="ISL Gloss (e.g. ME HELP NEED)"
            value={newLabelForm.islGloss}
            onChange={(e) => setNewLabelForm({ ...newLabelForm, islGloss: e.target.value })}
            required
            className="rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-xs text-white"
          />
          <input
            type="text"
            placeholder="English Translation"
            value={newLabelForm.englishTranslation}
            onChange={(e) => setNewLabelForm({ ...newLabelForm, englishTranslation: e.target.value })}
            required
            className="rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-xs text-white"
          />
          <div className="flex gap-2">
            <input
              type="text"
              placeholder="Kannada Translation"
              value={newLabelForm.kannadaTranslation}
              onChange={(e) => setNewLabelForm({ ...newLabelForm, kannadaTranslation: e.target.value })}
              className="flex-1 rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-xs text-white"
            />
            <button
              type="submit"
              className="rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-500 whitespace-nowrap"
            >
              Create
            </button>
          </div>
        </form>
      )}

      {/* Split Workspace: Label Selector + Capture Deck */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        <div className="rounded-xl border border-slate-800 bg-[#0D1424] flex flex-col max-h-[600px]">
          <div className="px-4 py-3 border-b border-slate-800 flex items-center justify-between text-xs">
            <span className="font-semibold text-white">ISL Labels ({labels.length})</span>
            <span className="text-slate-400">
              {labelsSource === 'mongodb' ? 'MongoDB' : 'Taxonomy Seed'}
            </span>
          </div>
          <div className="overflow-y-auto divide-y divide-slate-800/70">
            {labels.map((lbl) => {
              const active = selectedLabel?.label === lbl.label;
              const recordedCount = sampleCountsByLabel.get(lbl.label) || 0;
              return (
                <button
                  key={lbl.label}
                  type="button"
                  onClick={() => {
                    setSelectedLabel(lbl);
                    setCustomGloss(lbl.islGloss);
                    setCustomEnglish(lbl.englishTranslation);
                    setCustomKannada(lbl.kannadaTranslation);
                  }}
                  className={`w-full text-left px-4 py-3 transition-colors ${
                    active ? 'bg-indigo-600/20' : 'hover:bg-slate-800/40'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-white font-mono">{lbl.label}</span>
                    <span className="text-[11px] font-mono text-sky-400">
                      {lbl.sampleType}
                      {systemStatus?.mongodb.connected ? ` · ${recordedCount} saved` : ''}
                    </span>
                  </div>
                  <div className="text-xs text-slate-300 mt-1">
                    {lbl.englishTranslation}
                    {lbl.kannadaTranslation ? (
                      <span className="text-slate-400"> · {lbl.kannadaTranslation}</span>
                    ) : null}
                  </div>
                  <div className="text-[11px] text-slate-400 mt-0.5">
                    {lbl.subcategory} · <span className="font-mono">{lbl.islGloss}</span>
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        {/* Capture & Annotation Panel */}
        <div className="xl:col-span-2 space-y-4">
          <div className="rounded-xl border border-slate-800 bg-[#0D1424] p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <div className="text-xs text-indigo-400 font-mono">
                  {selectedLabel?.label || 'Select a label'} · {selectedLabel?.sampleType || ''}
                </div>
                <h2 className="text-base font-semibold text-white">
                  {selectedLabel?.englishTranslation || 'Select a target sign or sentence'}
                </h2>
              </div>

              <div className="flex items-center gap-1 rounded-lg bg-[#070B14] p-1 border border-slate-800 text-xs">
                <button
                  type="button"
                  onClick={() => setCaptureSource('webcam')}
                  className={`px-3 py-1 rounded-md transition-colors ${
                    captureSource === 'webcam' ? 'bg-indigo-600 text-white' : 'text-slate-400'
                  }`}
                >
                  Webcam Capture
                </button>
                <button
                  type="button"
                  onClick={() => {
                    stopWebcam();
                    setCaptureSource('video_upload');
                  }}
                  className={`px-3 py-1 rounded-md transition-colors ${
                    captureSource === 'video_upload' ? 'bg-indigo-600 text-white' : 'text-slate-400'
                  }`}
                >
                  Upload Video
                </button>
              </div>
            </div>

            {captureSource === 'webcam' ? (
              <div className="space-y-3">
                <div className="relative aspect-video rounded-lg bg-[#050811] border border-slate-800 overflow-hidden flex items-center justify-center">
                  <video
                    ref={videoRef}
                    muted
                    playsInline
                    className={`h-full w-full object-contain -scale-x-100 ${cameraReady ? 'block' : 'hidden'}`}
                  />
                  <canvas
                    ref={canvasRef}
                    className={`pointer-events-none absolute inset-0 h-full w-full object-contain ${
                      cameraReady ? 'block' : 'hidden'
                    }`}
                  />
                  {!cameraReady && (
                    <button
                      type="button"
                      onClick={startCaptureCamera}
                      className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-500"
                    >
                      <Camera className="h-4 w-4" />
                      Enable Dataset Webcam
                    </button>
                  )}
                </div>

                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={handleToggleRecording}
                      disabled={!cameraReady}
                      className={`inline-flex items-center gap-1.5 rounded-lg px-4 py-2 text-xs font-semibold text-white disabled:opacity-40 ${
                        isRecording ? 'bg-red-600 hover:bg-red-500' : 'bg-indigo-600 hover:bg-indigo-500'
                      }`}
                    >
                      {isRecording ? <Square className="h-3.5 w-3.5" /> : <Camera className="h-3.5 w-3.5" />}
                      {isRecording ? 'Stop Recording' : 'Record Sequence'}
                    </button>
                    {cameraReady && (
                      <button
                        type="button"
                        onClick={stopWebcam}
                        className="rounded-lg border border-slate-700 px-3 py-2 text-xs text-slate-300 hover:bg-slate-800"
                      >
                        Close Camera
                      </button>
                    )}
                  </div>
                  <div className="text-xs font-mono text-slate-300 tabular-nums">
                    Captured: {capturedFrames.length} chronological frames (176-dim)
                  </div>
                </div>
              </div>
            ) : (
              <div className="rounded-lg border border-dashed border-slate-700 bg-[#070B14] p-6 text-center space-y-3">
                <video ref={extractVidRef} muted playsInline className="hidden" />
                <label className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-500 cursor-pointer">
                  <Upload className="h-4 w-4" />
                  Choose Recorded Video for Sequence Extraction
                  <input
                    type="file"
                    accept="video/mp4,video/webm,video/quicktime"
                    onChange={handleDatasetVideoUpload}
                    className="hidden"
                  />
                </label>
                <div className="text-xs font-mono text-slate-400">
                  Extracted frames ready: {capturedFrames.length}
                  {videoMetadata?.filename ? ` · ${videoMetadata.filename}` : ''}
                </div>
              </div>
            )}

            {/* Annotation, Lighting & Anonymized Signer Metadata */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-3 pt-2">
              <div>
                <label className="block text-xs text-slate-400 mb-1">Anonymized Signer ID</label>
                <input
                  type="text"
                  value={signerCode}
                  onChange={(e) => setSignerCode(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-xs text-white font-mono"
                />
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">Dominant Hand</label>
                <select
                  value={signerHandedness}
                  onChange={(e) => setSignerHandedness(e.target.value as 'right' | 'left' | 'ambidextrous')}
                  className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-xs text-white"
                >
                  <option value="right">Right-handed</option>
                  <option value="left">Left-handed</option>
                  <option value="ambidextrous">Ambidextrous</option>
                </select>
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">Lighting Condition</label>
                <select
                  value={lightingCondition}
                  onChange={(e) => setLightingCondition(e.target.value as LightingCondition)}
                  className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-xs text-white"
                >
                  {LIGHTING_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">ISL Gloss Annotation</label>
                <input
                  type="text"
                  value={customGloss}
                  onChange={(e) => setCustomGloss(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-xs text-white font-mono"
                />
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">English Translation</label>
                <input
                  type="text"
                  value={customEnglish}
                  onChange={(e) => setCustomEnglish(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-xs text-white"
                />
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">Kannada Translation (ಕನ್ನಡ)</label>
                <input
                  type="text"
                  value={customKannada}
                  onChange={(e) => setCustomKannada(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-xs text-white"
                />
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3 pt-2">
              <div className="text-xs text-slate-400">
                {systemStatus?.mongodb.connected
                  ? 'Validates 176-dim frames, rejects duplicates, and saves to MongoDB dataset_samples.'
                  : 'MongoDB Atlas must be connected to persist dataset samples.'}
              </div>
              <button
                type="button"
                onClick={handleSaveSample}
                disabled={saving || capturedFrames.length === 0 || !selectedLabel || !systemStatus?.mongodb.connected}
                className="rounded-lg bg-gradient-to-r from-indigo-600 to-violet-600 px-5 py-2 text-xs font-semibold text-white hover:from-indigo-500 hover:to-violet-500 disabled:opacity-40 transition-all"
              >
                {saving ? 'Validating & Saving...' : 'Save Sample to MongoDB'}
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* Saved Samples Table */}
      <section className="rounded-xl border border-slate-800 bg-[#0D1424] overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-800 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-white">
              Recorded Samples ({displayedSamples.length})
            </h2>
            <p className="text-xs text-slate-400">
              Inspect 176-dim tracking quality or delete incorrect examples · Real MongoDB records only
            </p>
          </div>
          {selectedLabel && (
            <button
              type="button"
              onClick={() => setFilterBySelectedLabel((v) => !v)}
              className={`rounded-lg border px-3 py-1.5 text-xs transition-colors ${
                filterBySelectedLabel
                  ? 'border-indigo-500 bg-indigo-600/20 text-indigo-200'
                  : 'border-slate-700 text-slate-300 hover:bg-slate-800'
              }`}
            >
              {filterBySelectedLabel
                ? `Showing: ${selectedLabel.label}`
                : `Filter by ${selectedLabel.label}`}
            </button>
          )}
        </div>

        {!systemStatus?.mongodb.connected ? (
          <div className="p-6 text-center text-xs text-slate-400">
            Connect <code className="font-mono text-indigo-300">MONGODB_URI</code> to view and persist recorded dataset samples.
          </div>
        ) : displayedSamples.length === 0 ? (
          <div className="p-6 text-center text-xs text-slate-400">
            No samples recorded {filterBySelectedLabel && selectedLabel ? `for ${selectedLabel.label}` : 'in this view'} yet.
            Record via webcam or upload a video above to build real ISL training data.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-[#070B14] text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="px-4 py-3 font-medium">Sample ID</th>
                  <th className="px-4 py-3 font-medium">Label</th>
                  <th className="px-4 py-3 font-medium">Source / Lighting</th>
                  <th className="px-4 py-3 font-medium">Anonymized Signer</th>
                  <th className="px-4 py-3 font-medium">Meaning</th>
                  <th className="px-4 py-3 font-medium text-right">Frames</th>
                  <th className="px-4 py-3 font-medium text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {displayedSamples.map((s) => (
                  <tr key={s.sampleId} className="hover:bg-slate-800/30">
                    <td className="px-4 py-3 font-mono text-slate-200">{s.sampleId}</td>
                    <td className="px-4 py-3 font-mono text-indigo-300">{s.label}</td>
                    <td className="px-4 py-3 text-slate-300">
                      {s.source} · {s.lightingCondition || 'indoor_bright'}
                    </td>
                    <td className="px-4 py-3 font-mono text-slate-400">{s.signerCode}</td>
                    <td className="px-4 py-3 text-slate-200">
                      {s.englishTranslation}
                      {s.kannadaTranslation ? ` · ${s.kannadaTranslation}` : ''}
                    </td>
                    <td className="px-4 py-3 font-mono text-right text-slate-300 tabular-nums">
                      {s.frameCount}
                    </td>
                    <td className="px-4 py-3 text-right">
                      <div className="inline-flex items-center gap-1">
                        <button
                          type="button"
                          onClick={() => handleReviewSample(s.sampleId)}
                          disabled={loadingReview}
                          className="inline-flex items-center gap-1 rounded px-2 py-1 text-sky-400 hover:bg-sky-500/15"
                          title="Inspect sample landmark frames"
                        >
                          <Eye className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          onClick={() => handleDeleteSample(s.sampleId)}
                          className="inline-flex items-center gap-1 rounded px-2 py-1 text-red-400 hover:bg-red-500/15"
                          title="Delete incorrect sample (requires admin)"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Review Sample Inspector Modal */}
      {reviewSample && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4">
          <div className="w-full max-w-2xl rounded-xl border border-slate-700 bg-[#0D1424] p-5 space-y-4 max-h-[90vh] overflow-y-auto">
            <div className="flex items-start justify-between gap-4 border-b border-slate-800 pb-3">
              <div>
                <div className="text-xs font-mono text-indigo-300">{reviewSample.sampleId} · {reviewSample.label}</div>
                <h3 className="text-base font-semibold text-white">
                  {reviewSample.englishTranslation}
                  {reviewSample.kannadaTranslation ? ` (${reviewSample.kannadaTranslation})` : ''}
                </h3>
              </div>
              <button
                type="button"
                onClick={() => setReviewSample(null)}
                className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
              <div className="rounded-lg border border-slate-800 bg-[#070B14] p-3">
                <div className="text-slate-400">Frames / FPS</div>
                <div className="mt-1 font-mono text-white">{reviewSample.frameCount} @ {reviewSample.fps} fps</div>
              </div>
              <div className="rounded-lg border border-slate-800 bg-[#070B14] p-3">
                <div className="text-slate-400">Duration</div>
                <div className="mt-1 font-mono text-white">{reviewSample.durationMs} ms</div>
              </div>
              <div className="rounded-lg border border-slate-800 bg-[#070B14] p-3">
                <div className="text-slate-400">Lighting</div>
                <div className="mt-1 font-mono text-sky-300">{reviewSample.lightingCondition || 'indoor_bright'}</div>
              </div>
              <div className="rounded-lg border border-slate-800 bg-[#070B14] p-3">
                <div className="text-slate-400">Signer</div>
                <div className="mt-1 font-mono text-slate-200 truncate">{reviewSample.signerCode}</div>
              </div>
            </div>

            <div className="rounded-lg border border-slate-800 bg-[#070B14] p-4 space-y-2 text-xs">
              <div className="font-semibold text-slate-200">Multimodal Tracking Coverage</div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 font-mono text-slate-300">
                <div>Left Hand: {reviewSample.presenceSummary.leftHandFrames}/{reviewSample.frameCount}</div>
                <div>Right Hand: {reviewSample.presenceSummary.rightHandFrames}/{reviewSample.frameCount}</div>
                <div>Pose: {reviewSample.presenceSummary.poseFrames}/{reviewSample.frameCount}</div>
                <div>Face: {reviewSample.presenceSummary.faceFrames}/{reviewSample.frameCount}</div>
              </div>
              {reviewSample.frames && reviewSample.frames.length > 0 && (
                <div className="pt-2 space-y-1">
                  <div className="text-[11px] text-slate-400">
                    Frame-by-frame Hand Detection Strip (Left / Right)
                  </div>
                  <div className="flex gap-0.5 h-4 overflow-hidden rounded bg-slate-900">
                    {reviewSample.frames.slice(0, 120).map((f) => {
                      const both = f.leftHandDetected && f.rightHandDetected;
                      const one = f.leftHandDetected || f.rightHandDetected;
                      return (
                        <div
                          key={f.frameIndex}
                          title={`Frame ${f.frameIndex}: L=${f.leftHandDetected} R=${f.rightHandDetected}`}
                          className={`flex-1 ${
                            both ? 'bg-emerald-500' : one ? 'bg-indigo-500' : 'bg-slate-700'
                          }`}
                        />
                      );
                    })}
                  </div>
                  <div className="text-[11px] text-slate-400">
                    Green = Both hands · Indigo = One hand · Slate = Neither hand detected
                  </div>
                </div>
              )}
              {reviewSample.videoMetadata?.filename && (
                <div className="pt-2 text-slate-400 font-mono">
                  Source Video: {reviewSample.videoMetadata.filename} ({reviewSample.videoMetadata.width}×{reviewSample.videoMetadata.height})
                </div>
              )}
            </div>

            <div className="flex items-center justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => handleDeleteSample(reviewSample.sampleId)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-red-500/40 bg-red-500/10 px-3.5 py-2 text-xs font-semibold text-red-300 hover:bg-red-500/20"
              >
                <Trash2 className="h-3.5 w-3.5" />
                Delete Incorrect Sample
              </button>
              <button
                type="button"
                onClick={() => setReviewSample(null)}
                className="rounded-lg bg-slate-800 px-4 py-2 text-xs font-medium text-white hover:bg-slate-700"
              >
                Close
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
