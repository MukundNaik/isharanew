import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Camera,
  CameraOff,
  CheckCircle2,
  HelpCircle,
  Pause,
  Play,
  Save,
  SlidersHorizontal,
} from 'lucide-react';
import { SpeechOutputBar } from '../components/SpeechOutputBar';
import { apiFetch } from '../lib/apiClient';
import {
  extractNonManualGrammaticalCues,
  GestureCompletionTracker,
  type GestureCycleState,
} from '../lib/continuousPipeline';
import {
  captureVideoSnapshotBase64,
  drawMultimodalOverlay,
  mediapipeEngine,
  type RawDetectionResult,
} from '../lib/mediapipeEngine';
import { speechEngine } from '../lib/speechEngine';
import type { MultimodalFrame, SystemStatusResponse } from '../types/ishara';

interface LiveRecognitionPageProps {
  systemStatus: SystemStatusResponse | null;
  onRefreshStatus: () => void;
}

interface LiveTelemetry {
  leftHand: boolean;
  rightHand: boolean;
  pose: boolean;
  face: boolean;
  fps: number;
  motionEnergy: number;
  browRaise: boolean;
  mouthAspect: number;
  headYaw: number;
  framesCaptured: number;
  gestureState: GestureCycleState;
  activeGestureFrames: number;
}

export const LiveRecognitionPage: React.FC<LiveRecognitionPageProps> = ({
  systemStatus,
  onRefreshStatus,
}) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);
  const pausedRef = useRef(false);
  const frameIndexRef = useRef(0);
  const lastFpsTickRef = useRef({ time: performance.now(), frames: 0, fps: 0 });
  const bufferRef = useRef<MultimodalFrame[]>([]);
  const snapshotMapRef = useRef<Map<number, string>>(new Map());
  const gestureTrackerRef = useRef(new GestureCompletionTracker({ cooldownMs: 800 }));
  const autoDetectRef = useRef(true);
  const autoSpeakRef = useRef(false);
  const inferenceBusyRef = useRef(false);
  const pendingSequenceRef = useRef<MultimodalFrame[] | null>(null);
  const lastRecognizedWordRef = useRef<{ label: string; atMs: number }>({ label: '', atMs: 0 });
  const confidenceThresholdRef = useRef(0.6);

  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>('');
  const [cameraActive, setCameraActive] = useState(false);
  const [paused, setPaused] = useState(false);
  const [mirrored, setMirrored] = useState(true);
  const [showPose, setShowPose] = useState(true);
  const [showFace, setShowFace] = useState(true);
  const [showPoseGuide, setShowPoseGuide] = useState(true);
  const [autoDetectOnCompletion, setAutoDetectOnCompletion] = useState(true);
  const [autoSpeak, setAutoSpeak] = useState(false);
  const [cooldownMs, setCooldownMs] = useState(800);
  const [confidenceThreshold, setConfidenceThreshold] = useState(0.6);

  const [trackerState, setTrackerState] = useState(mediapipeEngine.getState());
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [saveMessage, setSaveMessage] = useState<string | null>(null);
  const [inferring, setInferring] = useState(false);
  const [recognizedWordsLog, setRecognizedWordsLog] = useState<
    Array<{ label: string; english: string; kannada: string; confidence: number | null; at: string }>
  >([]);
  const [inferenceResult, setInferenceResult] = useState<{
    status: string;
    engine?: string;
    glosses: string[];
    english: string;
    kannada: string;
    confidence: number | null;
    observation?: string;
    message: string;
  } | null>(null);

  const [telemetry, setTelemetry] = useState<LiveTelemetry>({
    leftHand: false,
    rightHand: false,
    pose: false,
    face: false,
    fps: 0,
    motionEnergy: 0,
    browRaise: false,
    mouthAspect: 0,
    headYaw: 0,
    framesCaptured: 0,
    gestureState: 'IDLE',
    activeGestureFrames: 0,
  });

  useEffect(() => {
    autoDetectRef.current = autoDetectOnCompletion;
  }, [autoDetectOnCompletion]);

  useEffect(() => {
    autoSpeakRef.current = autoSpeak;
  }, [autoSpeak]);

  useEffect(() => {
    confidenceThresholdRef.current = confidenceThreshold;
  }, [confidenceThreshold]);

  useEffect(() => {
    gestureTrackerRef.current.setCooldownMs(cooldownMs);
  }, [cooldownMs]);

  const refreshDevices = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const all = await navigator.mediaDevices.enumerateDevices();
      const cams = all.filter((d) => d.kind === 'videoinput');
      setDevices(cams);
      if (cams.length > 0 && !selectedDeviceId) {
        setSelectedDeviceId(cams[0].deviceId);
      }
    } catch {
      // Permission not yet granted
    }
  }, [selectedDeviceId]);

  useEffect(() => {
    refreshDevices();
    return () => {
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
      }
    };
  }, [refreshDevices]);

  const collectSnapshotSlice = useCallback((sequence: MultimodalFrame[]): string[] => {
    const map = snapshotMapRef.current;
    const entries = Array.from(map.entries()).sort((a, b) => a[0] - b[0]);

    const pickNearest = (targetIdx: number): [number, string] | null => {
      if (entries.length === 0) return null;
      let best = entries[0];
      let bestDiff = Math.abs(entries[0][0] - targetIdx);
      for (let i = 1; i < entries.length; i++) {
        const diff = Math.abs(entries[i][0] - targetIdx);
        if (diff < bestDiff) {
          best = entries[i];
          bestDiff = diff;
        }
      }
      return best;
    };

    const picked: string[] = [];
    const seenKeys = new Set<number>();

    if (entries.length > 0 && sequence.length > 0) {
      const targets = [
        sequence[0].frameIndex,
        sequence[Math.floor(sequence.length * 0.45)].frameIndex,
        sequence[sequence.length - 1].frameIndex,
      ];
      for (const target of targets) {
        const match = pickNearest(target);
        if (match && !seenKeys.has(match[0])) {
          seenKeys.add(match[0]);
          picked.push(match[1]);
        }
      }
      // Also include latest captured snapshot if endIdx wasn't matched
      if (picked.length < 3) {
        const last = entries[entries.length - 1];
        if (!seenKeys.has(last[0])) picked.push(last[1]);
      }
    } else if (videoRef.current) {
      const snap = captureVideoSnapshotBase64(videoRef.current, 320, 0.68);
      if (snap) picked.push(snap);
    }

    const lastFrameIdx = sequence[sequence.length - 1]?.frameIndex ?? 0;
    for (const [key] of entries) {
      if (key <= lastFrameIdx) {
        map.delete(key);
      }
    }
    return picked.slice(0, 3);
  }, []);

  const submitSequenceForRecognition = useCallback(
    async (sequence: MultimodalFrame[]) => {
      if (sequence.length === 0) return;
      if (inferenceBusyRef.current) {
        pendingSequenceRef.current = sequence;
        return;
      }
      inferenceBusyRef.current = true;
      setInferring(true);
      setCameraError(null);

      try {
        const snapshots = collectSnapshotSlice(sequence);
        const nonManual = extractNonManualGrammaticalCues(sequence);
        const res = await apiFetch<{
          status: string;
          engine?: string;
          predictions: Array<{ label: string; confidence: number }>;
          englishText?: string;
          kannadaText?: string;
          confidence?: number | null;
          visualObservation?: string;
          message: string;
        }>('/api/recognition/infer', {
          method: 'POST',
          body: JSON.stringify({
            frames: sequence.slice(-60).map((f) => f.featureVector176),
            snapshots,
            nonManual,
            confidenceThreshold: confidenceThresholdRef.current,
          }),
        });

        const glosses = res.predictions.map((p) => p.label);
        const primaryLabel = glosses[0] || '';
        const now = Date.now();

        // Suppress duplicate consecutive identical word within short window
        if (
          res.status === 'RECOGNIZED' &&
          primaryLabel &&
          primaryLabel !== 'UNKNOWN_SIGN' &&
          !(
            lastRecognizedWordRef.current.label === primaryLabel &&
            now - lastRecognizedWordRef.current.atMs < 2500
          )
        ) {
          lastRecognizedWordRef.current = { label: primaryLabel, atMs: now };
          const englishWord = res.englishText || primaryLabel;
          setRecognizedWordsLog((prev) => [
            {
              label: primaryLabel,
              english: englishWord,
              kannada: res.kannadaText || '',
              confidence: res.confidence ?? null,
              at: new Date().toLocaleTimeString(),
            },
            ...prev.slice(0, 14),
          ]);
          if (autoSpeakRef.current && englishWord) {
            speechEngine.speak(englishWord, 'en-IN');
          }
        }

        setInferenceResult({
          status: res.status,
          engine: res.engine,
          glosses,
          english: res.englishText || '',
          kannada: res.kannadaText || '',
          confidence: res.confidence ?? null,
          observation: res.visualObservation,
          message: res.message,
        });
      } catch (err) {
        setCameraError(err instanceof Error ? err.message : 'Inference request failed.');
      } finally {
        inferenceBusyRef.current = false;
        setInferring(false);
        const queued = pendingSequenceRef.current;
        if (queued) {
          pendingSequenceRef.current = null;
          void submitSequenceForRecognition(queued);
        }
      }
    },
    [collectSnapshotSlice]
  );

  const stopCamera = useCallback(() => {
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    gestureTrackerRef.current.reset();
    snapshotMapRef.current.clear();
    pendingSequenceRef.current = null;
    mediapipeEngine.resetTimestamps();
    setCameraActive(false);
    setPaused(false);
    pausedRef.current = false;
  }, []);

  const runTrackingLoop = useCallback(() => {
    const step = () => {
      const video = videoRef.current;
      const canvas = canvasRef.current;
      if (!video || !canvas || !streamRef.current) return;

      if (!pausedRef.current && video.readyState >= 2) {
        if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
          canvas.width = video.videoWidth || 640;
          canvas.height = video.videoHeight || 480;
        }

        const nowMs = performance.now();
        const det: RawDetectionResult = mediapipeEngine.detectFrame(
          video,
          nowMs,
          frameIndexRef.current++
        );

        drawMultimodalOverlay(canvas, det, { mirrored, showPose, showFace });

        bufferRef.current.push(det.frame);
        if (bufferRef.current.length > 180) {
          bufferRef.current.shift();
        }

        // Capture frame-indexed lightweight snapshots across the full gesture arc
        const handsVisible = det.frame.leftHandDetected || det.frame.rightHandDetected;
        if (handsVisible && (det.frame.frameIndex % 2 === 0 || snapshotMapRef.current.size === 0)) {
          const snap = captureVideoSnapshotBase64(video, 320, 0.68);
          if (snap) {
            snapshotMapRef.current.set(det.frame.frameIndex, snap);
            if (snapshotMapRef.current.size > 40) {
              const oldestKey = snapshotMapRef.current.keys().next().value;
              if (oldestKey !== undefined) snapshotMapRef.current.delete(oldestKey);
            }
          }
        }

        const cycle = gestureTrackerRef.current.pushFrame(det.frame, nowMs);
        if (cycle.completedSequence && autoDetectRef.current) {
          void submitSequenceForRecognition(cycle.completedSequence);
        }

        const trackerSnap = gestureTrackerRef.current.getStatus();

        lastFpsTickRef.current.frames++;
        const elapsed = nowMs - lastFpsTickRef.current.time;
        if (elapsed >= 600) {
          lastFpsTickRef.current.fps = Math.round((lastFpsTickRef.current.frames * 1000) / elapsed);
          lastFpsTickRef.current.time = nowMs;
          lastFpsTickRef.current.frames = 0;
        }

        setTelemetry({
          leftHand: det.frame.leftHandDetected,
          rightHand: det.frame.rightHandDetected,
          pose: det.frame.poseDetected,
          face: det.frame.faceDetected,
          fps: lastFpsTickRef.current.fps,
          motionEnergy: cycle.motionEnergy,
          browRaise: det.frame.featureVector176[150] > 0.35,
          mouthAspect: Number(det.frame.featureVector176[167].toFixed(2)),
          headYaw: Number(det.frame.featureVector176[165].toFixed(2)),
          framesCaptured: bufferRef.current.length,
          gestureState: trackerSnap.state,
          activeGestureFrames: trackerSnap.activeFrameCount,
        });
      }

      rafRef.current = requestAnimationFrame(step);
    };

    rafRef.current = requestAnimationFrame(step);
  }, [mirrored, showFace, showPose, submitSequenceForRecognition]);

  const startCamera = async () => {
    setCameraError(null);
    setSaveMessage(null);
    stopCamera();

    try {
      const initRes = await mediapipeEngine.initialize();
      setTrackerState(initRes);
      if (!initRes.ready) {
        setCameraError(initRes.error || 'MediaPipe tracking failed to initialize.');
        return;
      }

      const constraints: MediaStreamConstraints = {
        video: selectedDeviceId
          ? { deviceId: { exact: selectedDeviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
          : { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
        audio: false,
      };

      const stream = await navigator.mediaDevices.getUserMedia(constraints);
      streamRef.current = stream;

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }

      bufferRef.current = [];
      snapshotMapRef.current.clear();
      frameIndexRef.current = 0;
      lastFpsTickRef.current = { time: performance.now(), frames: 0, fps: 0 };
      gestureTrackerRef.current.reset();
      mediapipeEngine.resetTimestamps();
      setCameraActive(true);
      setPaused(false);
      pausedRef.current = false;
      await refreshDevices();
      runTrackingLoop();
    } catch (err) {
      setCameraError(
        err instanceof Error
          ? `Camera access failed: ${err.message}`
          : 'Unable to access webcam. Please check browser camera permissions.'
      );
      stopCamera();
    }
  };

  const togglePause = () => {
    const next = !paused;
    pausedRef.current = next;
    setPaused(next);
  };

  const handleManualSequenceCheck = async () => {
    if (bufferRef.current.length === 0) {
      setCameraError('Capture frames with the webcam before running sequence inference.');
      return;
    }
    setCameraError(null);
    await submitSequenceForRecognition(bufferRef.current.slice(-36));
  };

  const handleSaveSessionToHistory = async () => {
    setSaveMessage(null);
    setCameraError(null);
    const frames = bufferRef.current;
    if (frames.length === 0) {
      setCameraError('No tracked frames available to log.');
      return;
    }
    const cues = extractNonManualGrammaticalCues(frames);
    try {
      const durationMs =
        frames.length > 1 ? Math.max(0, frames[frames.length - 1].timestampMs - frames[0].timestampMs) : 0;
      const res = await apiFetch<{ record: { sessionId: string } }>('/api/history', {
        method: 'POST',
        body: JSON.stringify({
          inputType: 'webcam',
          recognizedGlosses: inferenceResult?.glosses || [],
          englishText: inferenceResult?.english || '',
          kannadaText: inferenceResult?.kannada || '',
          confidence: inferenceResult?.confidence ?? null,
          processingStatus:
            inferenceResult?.status === 'RECOGNIZED' && inferenceResult.glosses.length
              ? 'RECOGNIZED'
              : inferenceResult?.status === 'UNKNOWN_SIGN'
                ? 'UNKNOWN_SIGN'
                : 'LANDMARKS_EXTRACTED_ONLY',
          outputLanguage: 'bilingual',
          modelVersion:
            inferenceResult?.engine === 'GEMINI_MULTIMODAL_VISION'
              ? systemStatus?.visionFallback?.model || 'gemini-3.5-flash-lite'
              : systemStatus?.models.continuous.version || null,
          frameCount: frames.length,
          durationMs,
          notes: `176-dim multimodal buffer · Q-brow:${cues.interrogativeBrowRaise} · HeadShake:${cues.headShakeNegationPattern}`,
        }),
      });
      setSaveMessage(`Session ${res.record.sessionId} saved to MongoDB recognition_history.`);
      onRefreshStatus();
    } catch (err) {
      setCameraError(err instanceof Error ? err.message : 'Failed to save session.');
    }
  };

  const modelStatus = systemStatus?.models.dynamic.status || 'MODEL_NOT_LOADED';
  const visionAvailable = Boolean(systemStatus?.visionFallback?.available);
  const recognitionReady = modelStatus === 'MODEL_READY' || visionAvailable;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold text-white">Live ISL Recognition</h1>
          <p className="text-xs text-slate-400 mt-0.5">
            Fast real-time two-hand landmark tracking, automatic gesture detection with cooldown, and English &amp; Kannada word translation.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={() => setShowPoseGuide((s) => !s)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-[#0D1424] px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800 transition-colors whitespace-nowrap"
          >
            <HelpCircle className="h-3.5 w-3.5 text-sky-400" />
            {showPoseGuide ? 'Hide Pose Guide' : 'Camera Pose Guide'}
          </button>

          {devices.length > 0 && (
            <select
              aria-label="Select camera device"
              value={selectedDeviceId}
              onChange={(e) => setSelectedDeviceId(e.target.value)}
              disabled={cameraActive}
              className="rounded-lg border border-slate-700 bg-[#0D1424] px-3 py-2 text-xs text-slate-200 focus:border-indigo-500 focus:outline-none disabled:opacity-50"
            >
              {devices.map((d, idx) => (
                <option key={d.deviceId || idx} value={d.deviceId}>
                  {d.label || `Camera ${idx + 1}`}
                </option>
              ))}
            </select>
          )}

          {!cameraActive ? (
            <button
              type="button"
              onClick={startCamera}
              className="inline-flex items-center gap-2 rounded-lg bg-gradient-to-r from-indigo-600 to-violet-600 px-4 py-2 text-xs font-semibold text-white hover:from-indigo-500 hover:to-violet-500 transition-all whitespace-nowrap"
            >
              <Camera className="h-4 w-4" />
              Start Webcam
            </button>
          ) : (
            <>
              <button
                type="button"
                onClick={togglePause}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-[#0D1424] px-3.5 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800 transition-colors whitespace-nowrap"
              >
                {paused ? <Play className="h-3.5 w-3.5" /> : <Pause className="h-3.5 w-3.5" />}
                {paused ? 'Resume' : 'Pause'}
              </button>
              <button
                type="button"
                onClick={stopCamera}
                className="inline-flex items-center gap-1.5 rounded-lg border border-red-500/40 bg-red-500/15 px-3.5 py-2 text-xs font-medium text-red-200 hover:bg-red-500/25 transition-colors whitespace-nowrap"
              >
                <CameraOff className="h-3.5 w-3.5" />
                Stop Webcam
              </button>
            </>
          )}
        </div>
      </div>

      {/* Camera Pose Visual Guide */}
      {showPoseGuide && (
        <section className="rounded-xl border border-slate-800 bg-[#0D1424] overflow-hidden grid grid-cols-1 lg:grid-cols-5 items-stretch">
          <div className="lg:col-span-2 bg-[#070B14] relative min-h-[190px]">
            <img
              src="/src/assets/images/ishara_camera_pose_guide_1797440569083.jpg"
              alt="Recommended waist-up signing posture ~70cm in front of webcam with both hands visible inside signing frame"
              referrerPolicy="no-referrer"
              className="h-full w-full object-cover"
            />
          </div>
          <div className="lg:col-span-3 p-5 flex flex-col justify-center space-y-3">
            <div className="text-xs font-semibold text-indigo-400">Recommended Signing Posture &amp; Camera Framing</div>
            <h2 className="text-sm font-semibold text-white">
              How to position yourself in front of the webcam for accurate two-hand &amp; facial landmark capture
            </h2>
            <ul className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-xs text-slate-300">
              <li>1. Sit ~60–80 cm back so head, shoulders, and torso fit cleanly inside the frame.</li>
              <li>2. Keep both hands raised between chest and chin height inside the signing zone.</li>
              <li>3. Hold steady (~0.3s) or complete a moving sign (THANK YOU chin-forward / Namaste, COME, GO) cleanly.</li>
              <li>4. Use even front lighting so all 21 landmarks per hand stay crisp and green/cyan.</li>
            </ul>
          </div>
        </section>
      )}

      {cameraError && (
        <div className="rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-xs text-red-200 flex items-center gap-2">
          <AlertTriangle className="h-4 w-4 shrink-0 text-red-400" />
          <span>{cameraError}</span>
        </div>
      )}

      {saveMessage && (
        <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-4 py-3 text-xs text-emerald-200 flex items-center gap-2">
          <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
          <span>{saveMessage}</span>
        </div>
      )}

      {/* Main Split Stage: Webcam Viewport + Detected Gesture & Multimodal Telemetry */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        <div className="xl:col-span-2 rounded-xl border border-slate-800 bg-[#0D1424] overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 border-b border-slate-800 text-xs">
            <div className="flex items-center gap-2">
              {cameraActive && !paused && (
                <span className="h-2 w-2 rounded-full bg-emerald-400 animate-pulse" aria-hidden="true" />
              )}
              <span className="font-medium text-slate-200">
                {!cameraActive
                  ? 'Camera Idle'
                  : paused
                    ? 'Tracking Paused'
                    : `Live Tracking · ${telemetry.fps} FPS`}
              </span>
              <span aria-hidden="true" className="text-slate-600">·</span>
              <span className="font-mono text-sky-400">
                {inferring ? 'Detecting Sign...' : `Cycle: ${telemetry.gestureState} (${telemetry.activeGestureFrames}f)`}
              </span>
            </div>

            <div className="flex flex-wrap items-center gap-3.5 text-xs text-slate-300">
              <label className="inline-flex items-center gap-1.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={autoDetectOnCompletion}
                  onChange={(e) => setAutoDetectOnCompletion(e.target.checked)}
                  className="accent-indigo-500"
                />
                Auto-Detect
              </label>
              <label className="inline-flex items-center gap-1.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={autoSpeak}
                  onChange={(e) => setAutoSpeak(e.target.checked)}
                  className="accent-indigo-500"
                />
                Auto-Speak
              </label>
              <label className="inline-flex items-center gap-1.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={mirrored}
                  onChange={(e) => setMirrored(e.target.checked)}
                  className="accent-indigo-500"
                />
                Mirror
              </label>
              <label className="inline-flex items-center gap-1.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={showPose}
                  onChange={(e) => setShowPose(e.target.checked)}
                  className="accent-indigo-500"
                />
                Pose
              </label>
              <label className="inline-flex items-center gap-1.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={showFace}
                  onChange={(e) => setShowFace(e.target.checked)}
                  className="accent-indigo-500"
                />
                Face
              </label>
            </div>
          </div>

          <div className="relative aspect-video bg-[#050811] flex items-center justify-center">
            <video
              ref={videoRef}
              playsInline
              muted
              className={`h-full w-full object-contain ${mirrored ? '-scale-x-100' : ''} ${
                cameraActive ? 'block' : 'hidden'
              }`}
            />
            <canvas
              ref={canvasRef}
              className={`pointer-events-none absolute inset-0 h-full w-full object-contain ${
                cameraActive ? 'block' : 'hidden'
              }`}
            />

            {!cameraActive && (
              <div className="text-center p-8 space-y-3 max-w-md">
                <Camera className="h-10 w-10 text-slate-600 mx-auto" />
                <p className="text-sm font-medium text-slate-200">
                  Start webcam and show any hand sign to translate into words
                </p>
                <p className="text-xs text-slate-400">
                  Left hand (cyan, 21 pts) and Right hand (violet, 21 pts) track continuously and translate completed signs into English &amp; Kannada words.
                </p>
              </div>
            )}
          </div>
        </div>

        {/* Right Detected Gesture, Translation & Telemetry Deck */}
        <div className="space-y-4">
          {/* Detected Gesture & Translation Output Card */}
          <div className="rounded-xl border border-slate-800 bg-[#0D1424] p-5 space-y-4">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-white">Detected Gesture &amp; Meaning</h2>
              <span
                className={`font-mono text-xs font-semibold ${
                  inferenceResult?.status === 'RECOGNIZED' || recognitionReady
                    ? 'text-emerald-400'
                    : 'text-amber-300'
                }`}
              >
                {inferring
                  ? 'RECOGNIZING...'
                  : inferenceResult?.status || (visionAvailable ? 'VISION_READY' : modelStatus)}
              </span>
            </div>

            {!recognitionReady || inferenceResult?.status === 'MODEL_NOT_LOADED' ? (
              <div className="rounded-lg border border-amber-500/25 bg-amber-500/10 p-3.5 text-xs text-amber-200 leading-relaxed space-y-1.5">
                <div className="font-semibold">MODEL_NOT_LOADED</div>
                <p>
                  Training data for the 17 everyday ISL gestures and a trained sequence model (or Vision API key) are
                  required before words can be predicted.
                </p>
              </div>
            ) : inferenceResult?.status === 'UNKNOWN_SIGN' ? (
              <div className="rounded-lg border border-slate-700 bg-[#070B14] p-3.5 text-xs text-slate-300 space-y-1">
                <div className="font-semibold text-amber-300">Uncertain / Unknown Gesture</div>
                <p>{inferenceResult.observation || inferenceResult.message}</p>
              </div>
            ) : (
              <div className="space-y-2.5">
                <div className="rounded-lg border border-indigo-500/30 bg-[#070B14] p-3.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[11px] text-slate-400">Recognized Sign</span>
                    {inferenceResult?.confidence !== null && inferenceResult?.confidence !== undefined && (
                      <span className="text-[11px] font-mono text-emerald-400">
                        {(inferenceResult.confidence * 100).toFixed(0)}% confidence
                      </span>
                    )}
                  </div>
                  <div className="mt-1 text-lg font-bold text-white">
                    {inferenceResult?.english ||
                      (cameraActive ? 'Show a hand sign in frame...' : 'Start webcam to detect signs')}
                  </div>
                  {inferenceResult?.glosses.length ? (
                    <div className="mt-0.5 text-xs font-mono text-indigo-300">
                      Label: {inferenceResult.glosses.join(' ')}
                    </div>
                  ) : null}
                  {inferenceResult?.observation ? (
                    <p className="mt-1.5 text-[11px] text-slate-400 leading-relaxed">
                      {inferenceResult.observation}
                    </p>
                  ) : null}
                </div>
                <div className="rounded-lg border border-slate-800 bg-[#070B14] p-3 text-xs">
                  <div className="text-[11px] text-slate-400">Kannada Translation (ಕನ್ನಡ)</div>
                  <div className="text-base font-medium text-sky-200 mt-0.5">
                    {inferenceResult?.kannada || '—'}
                  </div>
                </div>
              </div>
            )}

            {/* Threshold & Cooldown Controls */}
            <div className="space-y-3 text-xs pt-1">
              <div>
                <div className="flex items-center justify-between text-slate-400 mb-1">
                  <span className="inline-flex items-center gap-1.5">
                    <SlidersHorizontal className="h-3.5 w-3.5" />
                    Confidence Threshold
                  </span>
                  <span className="font-mono text-slate-200 tabular-nums">{confidenceThreshold.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min="0.35"
                  max="0.95"
                  step="0.05"
                  value={confidenceThreshold}
                  onChange={(e) => setConfidenceThreshold(Number(e.target.value))}
                  className="w-full accent-indigo-500"
                />
              </div>

              <div>
                <div className="flex items-center justify-between text-slate-400 mb-1">
                  <span>Completion Cooldown</span>
                  <span className="font-mono text-slate-200 tabular-nums">{(cooldownMs / 1000).toFixed(1)}s</span>
                </div>
                <input
                  type="range"
                  min="400"
                  max="3000"
                  step="200"
                  value={cooldownMs}
                  onChange={(e) => setCooldownMs(Number(e.target.value))}
                  className="w-full accent-indigo-500"
                />
              </div>
            </div>

            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                onClick={handleManualSequenceCheck}
                disabled={inferring || telemetry.framesCaptured === 0}
                className="flex-1 rounded-lg bg-indigo-600 px-3 py-2 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-40 transition-colors whitespace-nowrap"
              >
                {inferring ? 'Detecting...' : 'Detect Sign Now'}
              </button>
              <button
                type="button"
                onClick={handleSaveSessionToHistory}
                disabled={telemetry.framesCaptured === 0}
                className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-700 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800 disabled:opacity-40 transition-colors whitespace-nowrap"
              >
                <Save className="h-3.5 w-3.5" />
                Log Session
              </button>
            </div>
          </div>

          {/* Multimodal Landmark Channels */}
          <div className="rounded-xl border border-slate-800 bg-[#0D1424] p-5 space-y-3">
            <h2 className="text-sm font-semibold text-white">Multimodal Landmark Channels</h2>

            <div className="space-y-2 text-xs">
              <div className="flex items-center justify-between py-1 border-b border-slate-800/80">
                <span className="text-slate-300">Left Hand (21 pts · Cyan)</span>
                <span className={`font-mono font-semibold ${telemetry.leftHand ? 'text-sky-400' : 'text-slate-500'}`}>
                  {telemetry.leftHand ? 'DETECTED (21/21)' : 'NOT IN FRAME'}
                </span>
              </div>
              <div className="flex items-center justify-between py-1 border-b border-slate-800/80">
                <span className="text-slate-300">Right Hand (21 pts · Violet)</span>
                <span className={`font-mono font-semibold ${telemetry.rightHand ? 'text-violet-400' : 'text-slate-500'}`}>
                  {telemetry.rightHand ? 'DETECTED (21/21)' : 'NOT IN FRAME'}
                </span>
              </div>
              <div className="flex items-center justify-between py-1 border-b border-slate-800/80">
                <span className="text-slate-300">Upper-Body Pose (8 anchors)</span>
                <span className={`font-mono font-semibold ${telemetry.pose ? 'text-indigo-400' : 'text-slate-500'}`}>
                  {telemetry.pose ? 'TRACKED' : 'INACTIVE'}
                </span>
              </div>
              <div className="flex items-center justify-between py-1 border-b border-slate-800/80">
                <span className="text-slate-300">Facial Cues (22 features)</span>
                <span className={`font-mono font-semibold ${telemetry.face ? 'text-amber-300' : 'text-slate-500'}`}>
                  {telemetry.face ? 'TRACKED' : 'INACTIVE'}
                </span>
              </div>
              <div className="flex items-center justify-between py-1">
                <span className="text-slate-400">Motion Energy / Brow / Yaw</span>
                <span className="font-mono text-slate-300 tabular-nums">
                  {telemetry.motionEnergy.toFixed(3)} · {telemetry.browRaise ? 'Q-BROW' : 'NEUTRAL'} · {telemetry.headYaw}
                </span>
              </div>
            </div>

            <div className="text-[11px] text-slate-400">
              Engines:{' '}
              {trackerState.loading
                ? 'Initializing WASM & Landmarkers...'
                : trackerState.ready
                  ? `Hands=${trackerState.handsReady ? 'OK' : 'NO'} · Pose=${trackerState.poseReady ? 'OK' : 'NO'} · Face=${trackerState.faceReady ? 'OK' : 'NO'}`
                  : 'Initialized on webcam start'}
            </div>
          </div>
        </div>
      </div>

      {recognizedWordsLog.length > 0 && (
        <section className="rounded-xl border border-slate-800 bg-[#0D1424] p-4 space-y-2">
          <div className="text-xs font-semibold text-white">Detected Sign Words (Cooldown-Filtered)</div>
          <div className="flex flex-wrap gap-2">
            {recognizedWordsLog.map((item, idx) => (
              <div key={idx} className="rounded-lg border border-slate-800 bg-[#070B14] px-3 py-2 text-xs">
                <span className="font-mono font-semibold text-indigo-300">{item.label}</span>
                <span className="text-slate-500 mx-1.5">·</span>
                <span className="text-white font-medium">{item.english}</span>
                {item.kannada && (
                  <>
                    <span className="text-slate-500 mx-1.5">·</span>
                    <span className="text-slate-300">{item.kannada}</span>
                  </>
                )}
              </div>
            ))}
          </div>
        </section>
      )}

      <SpeechOutputBar
        englishText={inferenceResult?.english || ''}
        kannadaText={inferenceResult?.kannada || ''}
      />
    </div>
  );
};
