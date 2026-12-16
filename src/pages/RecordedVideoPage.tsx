import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  FileVideo,
  Film,
  Loader2,
  Play,
  Save,
  Upload,
} from 'lucide-react';
import { SpeechOutputBar } from '../components/SpeechOutputBar';
import { apiFetch } from '../lib/apiClient';
import { computeHandMotionEnergy, extractNonManualGrammaticalCues, segmentSigningWindows } from '../lib/continuousPipeline';
import { captureVideoSnapshotBase64, drawMultimodalOverlay, mediapipeEngine } from '../lib/mediapipeEngine';
import type { MultimodalFrame, SystemStatusResponse } from '../types/ishara';

interface RecordedVideoPageProps {
  systemStatus: SystemStatusResponse | null;
  onRefreshStatus: () => void;
}

export const RecordedVideoPage: React.FC<RecordedVideoPageProps> = ({
  systemStatus,
  onRefreshStatus,
}) => {
  const maxVideoMb = systemStatus?.config.maxVideoMb ?? 50;
  const videoPreviewRef = useRef<HTMLVideoElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const hiddenExtractVideoRef = useRef<HTMLVideoElement | null>(null);
  const cancelRef = useRef(false);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [retentionConsent, setRetentionConsent] = useState(false);
  const [targetFps, setTargetFps] = useState(12);
  const [uploadId, setUploadId] = useState<string | null>(null);

  const [processing, setProcessing] = useState(false);
  const [progressPct, setProgressPct] = useState(0);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [frames, setFrames] = useState<MultimodalFrame[]>([]);
  const [selectedFrameIdx, setSelectedFrameIdx] = useState<number>(0);
  const [recognitionOutput, setRecognitionOutput] = useState<{
    status: string;
    glosses: string[];
    english: string;
    kannada: string;
    message: string;
  } | null>(null);

  useEffect(() => {
    return () => {
      cancelRef.current = true;
      if (videoUrl) URL.revokeObjectURL(videoUrl);
    };
  }, [videoUrl]);

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setError(null);
    setStatusMessage(null);
    setFrames([]);
    setRecognitionOutput(null);

    if (file.size > maxVideoMb * 1024 * 1024) {
      setError(`Video size (${(file.size / (1024 * 1024)).toFixed(1)} MB) exceeds MAX_VIDEO_MB limit of ${maxVideoMb} MB.`);
      return;
    }

    if (videoUrl) URL.revokeObjectURL(videoUrl);
    const localUrl = URL.createObjectURL(file);
    setSelectedFile(file);
    setVideoUrl(localUrl);

    // Server-side MIME/size validation & metadata audit
    try {
      const form = new FormData();
      form.append('video', file);
      form.append('retentionConsent', String(retentionConsent));
      const res = await apiFetch<{ validated: boolean; dbPersisted: boolean; upload: { uploadId: string } }>(
        '/api/videos/validate-upload',
        { method: 'POST', body: form }
      );
      setUploadId(res.upload.uploadId);
      setStatusMessage(
        `Video validated (${res.upload.uploadId}). ${
          res.dbPersisted ? 'Metadata logged in video_uploads.' : 'Processed locally in browser memory.'
        }`
      );
      onRefreshStatus();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Server video validation failed.');
    }
  };

  const extractChronologicalFrames = async () => {
    if (!videoUrl || !hiddenExtractVideoRef.current) return;
    setError(null);
    setProcessing(true);
    setProgressPct(0);
    setFrames([]);
    setRecognitionOutput(null);
    cancelRef.current = false;

    try {
      setStatusMessage('Initializing MediaPipe Hand, Pose, and Face landmarkers...');
      const tracker = await mediapipeEngine.initialize();
      if (!tracker.ready) {
        throw new Error(tracker.error || 'MediaPipe initialization failed.');
      }

      const vid = hiddenExtractVideoRef.current;
      vid.src = videoUrl;
      await new Promise<void>((resolve, reject) => {
        vid.onloadedmetadata = () => resolve();
        vid.onerror = () => reject(new Error('Unable to decode video stream in browser.'));
      });

      const durationSec = vid.duration;
      if (!Number.isFinite(durationSec) || durationSec <= 0) {
        throw new Error('Video duration could not be determined.');
      }

      const stepSec = 1 / targetFps;
      const totalSteps = Math.max(1, Math.floor(durationSec / stepSec));
      const batchSize = 15; // Yield periodically for memory-efficient processing
      const extracted: MultimodalFrame[] = [];
      const snapshots: string[] = [];
      const snapshotStepIndices = new Set([
        Math.floor(totalSteps * 0.15),
        Math.floor(totalSteps * 0.5),
        Math.floor(totalSteps * 0.85),
      ]);
      let prevTimestampMs = -1;

      setStatusMessage(`Extracting ~${totalSteps} chronological frames at ${targetFps} FPS...`);

      for (let i = 0; i < totalSteps; i++) {
        if (cancelRef.current) {
          setStatusMessage('Frame extraction cancelled.');
          setProcessing(false);
          return;
        }

        const targetTime = Math.min(durationSec - 0.01, i * stepSec);
        vid.currentTime = targetTime;
        await new Promise<void>((resolve) => {
          const onSeeked = () => {
            vid.removeEventListener('seeked', onSeeked);
            resolve();
          };
          vid.addEventListener('seeked', onSeeked, { once: true });
        });

        // MediaPipe VIDEO mode requires strictly increasing timestamps
        let tsMs = Math.round(targetTime * 1000) + 1;
        if (tsMs <= prevTimestampMs) tsMs = prevTimestampMs + 1;
        prevTimestampMs = tsMs;

        const det = mediapipeEngine.detectFrame(vid, tsMs, i);
        extracted.push(det.frame);

        if (snapshotStepIndices.has(i) || (snapshots.length === 0 && (det.frame.leftHandDetected || det.frame.rightHandDetected))) {
          const snap = captureVideoSnapshotBase64(vid, 320, 0.68);
          if (snap && snapshots.length < 3) snapshots.push(snap);
        }

        if (i === 0 && overlayCanvasRef.current) {
          overlayCanvasRef.current.width = vid.videoWidth || 640;
          overlayCanvasRef.current.height = vid.videoHeight || 360;
          drawMultimodalOverlay(overlayCanvasRef.current, det, { mirrored: false });
        }

        if ((i + 1) % batchSize === 0 || i === totalSteps - 1) {
          setProgressPct(Math.round(((i + 1) / totalSteps) * 100));
          setFrames([...extracted]);
          await new Promise((r) => setTimeout(r, 0));
        }
      }

      if (uploadId) {
        await apiFetch(`/api/videos/${encodeURIComponent(uploadId)}/extracted`, {
          method: 'POST',
          body: JSON.stringify({
            frameCount: extracted.length,
            durationMs: Math.round(durationSec * 1000),
          }),
        }).catch(() => {});
      }

      // Check backend model / multimodal vision inference
      const inferRes = await apiFetch<{
        status: string;
        predictions: Array<{ label: string; confidence: number }>;
        englishText?: string;
        kannadaText?: string;
        message: string;
      }>('/api/recognition/infer', {
        method: 'POST',
        body: JSON.stringify({
          frames: extracted.slice(0, 180).map((f) => f.featureVector176),
          snapshots,
          nonManual: extractNonManualGrammaticalCues(extracted),
        }),
      });

      setRecognitionOutput({
        status: inferRes.status,
        glosses: inferRes.predictions.map((p) => p.label),
        english: inferRes.englishText || '',
        kannada: inferRes.kannadaText || '',
        message: inferRes.message,
      });

      setStatusMessage(
        `Extracted ${extracted.length} chronological 176-dim frames across ${durationSec.toFixed(1)}s.`
      );
      onRefreshStatus();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Video extraction failed.');
    } finally {
      setProcessing(false);
    }
  };

  const inspectFrame = (idx: number) => {
    setSelectedFrameIdx(idx);
    const f = frames[idx];
    if (f && videoPreviewRef.current) {
      videoPreviewRef.current.currentTime = f.timestampMs / 1000;
    }
  };

  const downloadTranscript = () => {
    const segments = segmentSigningWindows(frames);
    const payload = {
      exportedAt: new Date().toISOString(),
      filename: selectedFile?.name || 'video',
      uploadId,
      modelStatus: recognitionOutput?.status || systemStatus?.models.continuous.status || 'MODEL_NOT_LOADED',
      recognizedGlosses: recognitionOutput?.glosses || [],
      englishText: recognitionOutput?.english || '',
      kannadaText: recognitionOutput?.kannada || '',
      frameCount: frames.length,
      detectedMotionSegments: segments,
      frames: frames.map((f) => ({
        frameIndex: f.frameIndex,
        timestampMs: f.timestampMs,
        presenceMask: f.presenceMask,
        featureVector176: f.featureVector176,
      })),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${(selectedFile?.name || 'ishara_video').replace(/\.[^.]+$/, '')}_landmarks_transcript.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const logVideoSession = async () => {
    if (frames.length === 0) return;
    setError(null);
    try {
      const durationMs =
        frames.length > 1 ? Math.max(0, frames[frames.length - 1].timestampMs - frames[0].timestampMs) : 0;
      await apiFetch('/api/history', {
        method: 'POST',
        body: JSON.stringify({
          inputType: 'video_upload',
          recognizedGlosses: recognitionOutput?.glosses || [],
          englishText: recognitionOutput?.english || '',
          kannadaText: recognitionOutput?.kannada || '',
          processingStatus:
            recognitionOutput?.status === 'MODEL_READY' && recognitionOutput.glosses.length
              ? 'RECOGNIZED'
              : 'LANDMARKS_EXTRACTED_ONLY',
          outputLanguage: 'bilingual',
          modelVersion: systemStatus?.models.continuous.version || null,
          frameCount: frames.length,
          durationMs,
          notes: `Video: ${selectedFile?.name || 'uploaded'} (${uploadId || 'local'})`,
        }),
      });
      setStatusMessage('Video processing session logged to MongoDB recognition_history.');
      onRefreshStatus();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to save history record.');
    }
  };

  const selectedFrame = frames[selectedFrameIdx] || null;
  const prevSelected = selectedFrameIdx > 0 ? frames[selectedFrameIdx - 1] : null;
  const segments = segmentSigningWindows(frames);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold text-white">Recorded Video Recognition</h1>
          <p className="text-xs text-slate-400 mt-0.5">
            Upload ISL videos (max {maxVideoMb} MB), extract batched chronological 176-dim sequences, and inspect frames.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <label className="inline-flex items-center gap-2 rounded-lg bg-gradient-to-r from-indigo-600 to-violet-600 px-4 py-2 text-xs font-semibold text-white hover:from-indigo-500 hover:to-violet-500 cursor-pointer transition-all whitespace-nowrap">
            <Upload className="h-4 w-4" />
            Select Video File
            <input
              type="file"
              accept="video/mp4,video/webm,video/quicktime,video/x-matroska,video/ogg"
              onChange={handleFileChange}
              className="hidden"
            />
          </label>
          {frames.length > 0 && (
            <button
              type="button"
              onClick={downloadTranscript}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-[#0D1424] px-3.5 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800 transition-colors whitespace-nowrap"
            >
              <Download className="h-3.5 w-3.5" />
              Download Sequence JSON
            </button>
          )}
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-xs text-red-200 flex items-center gap-2">
          <AlertTriangle className="h-4 w-4 shrink-0 text-red-400" />
          <span>{error}</span>
        </div>
      )}

      {statusMessage && (
        <div className="rounded-xl border border-indigo-500/30 bg-indigo-500/10 px-4 py-3 text-xs text-indigo-200 flex items-center gap-2">
          <CheckCircle2 className="h-4 w-4 shrink-0 text-indigo-400" />
          <span>{statusMessage}</span>
        </div>
      )}

      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        {/* Video Preview & Extraction Controls */}
        <div className="xl:col-span-2 space-y-4">
          <div className="rounded-xl border border-slate-800 bg-[#0D1424] overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 border-b border-slate-800 text-xs">
              <div className="flex items-center gap-2 text-slate-200 font-medium">
                <Film className="h-4 w-4 text-sky-400" />
                <span className="truncate max-w-xs">
                  {selectedFile ? selectedFile.name : 'No video selected'}
                </span>
              </div>
              {selectedFile && (
                <span className="font-mono text-slate-400 tabular-nums">
                  {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB / {maxVideoMb} MB max
                </span>
              )}
            </div>

            <div className="relative aspect-video bg-[#050811] flex items-center justify-center">
              {videoUrl ? (
                <>
                  <video
                    ref={videoPreviewRef}
                    src={videoUrl}
                    controls
                    className="h-full w-full object-contain"
                  />
                  <canvas
                    ref={overlayCanvasRef}
                    className="pointer-events-none absolute inset-0 h-full w-full object-contain opacity-80"
                  />
                </>
              ) : (
                <div className="text-center p-8 space-y-2">
                  <FileVideo className="h-10 w-10 text-slate-600 mx-auto" />
                  <p className="text-sm text-slate-300">Upload an MP4, WebM, MOV, or MKV video to begin</p>
                  <p className="text-xs text-slate-500">
                    Raw videos are processed ephemerally and never retained indefinitely on the server.
                  </p>
                </div>
              )}
              <video ref={hiddenExtractVideoRef} muted playsInline className="hidden" />
            </div>

            <div className="p-4 border-t border-slate-800 flex flex-wrap items-center justify-between gap-4">
              <div className="flex flex-wrap items-center gap-4 text-xs">
                <label className="inline-flex items-center gap-2 text-slate-300">
                  <span>Sampling FPS:</span>
                  <select
                    value={targetFps}
                    onChange={(e) => setTargetFps(Number(e.target.value))}
                    disabled={processing}
                    className="rounded-md border border-slate-700 bg-[#070B14] px-2.5 py-1 text-xs text-white"
                  >
                    <option value={8}>8 FPS (Long Videos)</option>
                    <option value={12}>12 FPS (Balanced)</option>
                    <option value={15}>15 FPS</option>
                    <option value={24}>24 FPS (High Precision)</option>
                  </select>
                </label>

                <label className="inline-flex items-center gap-2 text-slate-400 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={retentionConsent}
                    onChange={(e) => setRetentionConsent(e.target.checked)}
                    className="accent-indigo-500"
                  />
                  <span>Log upload metadata in MongoDB (24h auto-purge)</span>
                </label>
              </div>

              <div className="flex items-center gap-2">
                {processing ? (
                  <button
                    type="button"
                    onClick={() => {
                      cancelRef.current = true;
                    }}
                    className="rounded-lg border border-red-500/40 bg-red-500/15 px-3.5 py-2 text-xs font-medium text-red-200 hover:bg-red-500/25"
                  >
                    Cancel Extraction
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={extractChronologicalFrames}
                    disabled={!videoUrl}
                    className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-40 transition-colors whitespace-nowrap"
                  >
                    <Play className="h-3.5 w-3.5" />
                    Extract Landmarks &amp; Analyze
                  </button>
                )}
              </div>
            </div>

            {processing && (
              <div className="px-4 pb-4 space-y-1.5">
                <div className="flex items-center justify-between text-xs text-slate-300">
                  <span className="inline-flex items-center gap-1.5">
                    <Loader2 className="h-3.5 w-3.5 animate-spin text-indigo-400" />
                    Processing batched frames...
                  </span>
                  <span className="font-mono tabular-nums">{progressPct}%</span>
                </div>
                <div className="h-2 rounded-full bg-slate-800 overflow-hidden">
                  <div
                    className="h-full bg-gradient-to-r from-indigo-500 to-sky-400 transition-all duration-200"
                    style={{ width: `${progressPct}%` }}
                  />
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Right Recognition & Frame Inspection Deck */}
        <div className="space-y-4">
          <div className="rounded-xl border border-slate-800 bg-[#0D1424] p-5 space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-white">Recognition Result</h2>
              <span className="font-mono text-xs text-amber-300">
                {recognitionOutput?.status || systemStatus?.models.continuous.status || 'MODEL_NOT_LOADED'}
              </span>
            </div>

            {recognitionOutput?.status === 'RECOGNIZED' && recognitionOutput.glosses.length > 0 ? (
              <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 p-3.5 text-xs space-y-1.5">
                <div className="text-emerald-300 font-semibold">Detected Meaning</div>
                <div className="text-base font-bold text-white">{recognitionOutput.english}</div>
                {recognitionOutput.kannada && (
                  <div className="text-sm text-sky-200">{recognitionOutput.kannada}</div>
                )}
                <div className="font-mono text-indigo-300 pt-0.5">{recognitionOutput.glosses.join(' ')}</div>
              </div>
            ) : (
              <div className="rounded-lg border border-amber-500/25 bg-amber-500/10 p-3 text-xs text-amber-200 leading-relaxed">
                {recognitionOutput?.message ||
                  'Upload and extract a video to recognize the hand signs and inspect chronological 176-dim frames.'}
              </div>
            )}

            <div className="grid grid-cols-2 gap-3 text-xs pt-1">
              <div className="rounded-lg border border-slate-800 bg-[#070B14] p-3">
                <div className="text-slate-400">Extracted Frames</div>
                <div className="mt-1 font-mono text-base font-bold text-white tabular-nums">{frames.length}</div>
              </div>
              <div className="rounded-lg border border-slate-800 bg-[#070B14] p-3">
                <div className="text-slate-400">Active Sign Windows</div>
                <div className="mt-1 font-mono text-base font-bold text-white tabular-nums">{segments.length}</div>
              </div>
            </div>

            <button
              type="button"
              onClick={logVideoSession}
              disabled={frames.length === 0}
              className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-700 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800 disabled:opacity-40 transition-colors"
            >
              <Save className="h-3.5 w-3.5" />
              Save Session to MongoDB History
            </button>
          </div>

          <div className="rounded-xl border border-slate-800 bg-[#0D1424] p-5 space-y-3">
            <h2 className="text-sm font-semibold text-white">Frame-by-Frame Inspector</h2>
            {selectedFrame ? (
              <div className="space-y-3 text-xs">
                <div className="flex items-center justify-between text-slate-300">
                  <span>Frame #{selectedFrame.frameIndex}</span>
                  <span className="font-mono text-sky-400 tabular-nums">{selectedFrame.timestampMs} ms</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={Math.max(0, frames.length - 1)}
                  value={selectedFrameIdx}
                  onChange={(e) => inspectFrame(Number(e.target.value))}
                  className="w-full accent-indigo-500"
                />
                <div className="grid grid-cols-2 gap-2 font-mono text-[11px]">
                  <div className="rounded border border-slate-800 bg-[#070B14] px-2.5 py-1.5">
                    L-Hand: {selectedFrame.leftHandDetected ? '21 pts' : 'Absent'}
                  </div>
                  <div className="rounded border border-slate-800 bg-[#070B14] px-2.5 py-1.5">
                    R-Hand: {selectedFrame.rightHandDetected ? '21 pts' : 'Absent'}
                  </div>
                  <div className="rounded border border-slate-800 bg-[#070B14] px-2.5 py-1.5">
                    Pose: {selectedFrame.poseDetected ? 'Tracked' : 'Absent'}
                  </div>
                  <div className="rounded border border-slate-800 bg-[#070B14] px-2.5 py-1.5">
                    Energy: {computeHandMotionEnergy(prevSelected, selectedFrame).toFixed(3)}
                  </div>
                </div>
              </div>
            ) : (
              <p className="text-xs text-slate-400">
                Extract frames to scrub through chronological 176-dim timestamps and hand presence masks.
              </p>
            )}
          </div>
        </div>
      </div>

      <SpeechOutputBar
        englishText={recognitionOutput?.english || ''}
        kannadaText={recognitionOutput?.kannada || ''}
      />
    </div>
  );
};
