import {
  FaceLandmarker,
  FilesetResolver,
  HandLandmarker,
  PoseLandmarker,
} from '@mediapipe/tasks-vision';
import { extractFeatureVector176, type FacialInput } from './featureSchema176';
import type { LandmarkPoint, MultimodalFrame } from '../types/ishara';

export interface TrackingInitState {
  ready: boolean;
  loading: boolean;
  error: string | null;
  handsReady: boolean;
  poseReady: boolean;
  faceReady: boolean;
}

export interface RawDetectionResult {
  leftHand: LandmarkPoint[] | null;
  rightHand: LandmarkPoint[] | null;
  poseUpperBody: LandmarkPoint[] | null;
  faceLandmarks: LandmarkPoint[] | null;
  blendshapes: Record<string, number>;
  frame: MultimodalFrame;
}

const HAND_CONNECTIONS: Array<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

const UPPER_POSE_CONNECTIONS: Array<[number, number]> = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [0, 11], [0, 12],
];

let mediaPipeConsoleFilterInstalled = false;

/**
 * MediaPipe's Emscripten WASM runtime writes benign C++ informational messages
 * (such as "INFO: Created TensorFlow Lite XNNPACK delegate for CPU.") to stderr,
 * which browsers emit as console.error. Route only those INFO notices to console.debug
 * while preserving all actual errors untouched.
 */
function installMediaPipeConsoleFilter(): void {
  if (mediaPipeConsoleFilterInstalled || typeof window === 'undefined') return;
  mediaPipeConsoleFilterInstalled = true;

  const originalError = console.error.bind(console);
  console.error = (...args: unknown[]) => {
    const first = typeof args[0] === 'string' ? args[0].trim() : '';
    if (
      first.startsWith('INFO: ') ||
      first.startsWith('WARNING: All log messages before absl::InitializeLog') ||
      /^I\d{4}\s+.*Created TensorFlow Lite/i.test(first) ||
      /^W\d{4}\s+.*Feedback manager requires a model/i.test(first)
    ) {
      console.debug(...args);
      return;
    }
    originalError(...args);
  };
}

class MultimodalMediaPipeEngine {
  private handLandmarker: HandLandmarker | null = null;
  private poseLandmarker: PoseLandmarker | null = null;
  private faceLandmarker: FaceLandmarker | null = null;
  private initPromise: Promise<TrackingInitState> | null = null;
  private lastHandTs = -1;
  private lastPoseTs = -1;
  private lastFaceTs = -1;
  private cachedPose: LandmarkPoint[] | null = null;
  private cachedFace: LandmarkPoint[] | null = null;
  private cachedBlendshapes: Record<string, number> = {};
  private state: TrackingInitState = {
    ready: false,
    loading: false,
    error: null,
    handsReady: false,
    poseReady: false,
    faceReady: false,
  };

  public getState(): TrackingInitState {
    return { ...this.state };
  }

  public resetTimestamps(): void {
    this.lastHandTs = -1;
    this.lastPoseTs = -1;
    this.lastFaceTs = -1;
    this.cachedPose = null;
    this.cachedFace = null;
    this.cachedBlendshapes = {};
  }

  public async initialize(): Promise<TrackingInitState> {
    if (this.state.ready) return this.getState();
    if (this.initPromise) return this.initPromise;

    installMediaPipeConsoleFilter();
    this.state = { ...this.state, loading: true, error: null };

    this.initPromise = (async () => {
      try {
        const vision = await FilesetResolver.forVisionTasks('/mediapipe/wasm');

        const [handRes, poseRes, faceRes] = await Promise.allSettled([
          HandLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: '/mediapipe/models/hand_landmarker.task',
              delegate: 'CPU',
            },
            runningMode: 'VIDEO',
            numHands: 2,
            minHandDetectionConfidence: 0.35,
            minHandPresenceConfidence: 0.35,
            minTrackingConfidence: 0.35,
          }),
          PoseLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: '/mediapipe/models/pose_landmarker_lite.task',
              delegate: 'CPU',
            },
            runningMode: 'VIDEO',
            numPoses: 1,
            minPoseDetectionConfidence: 0.4,
            minPosePresenceConfidence: 0.4,
            minTrackingConfidence: 0.4,
          }),
          FaceLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: '/mediapipe/models/face_landmarker.task',
              delegate: 'CPU',
            },
            runningMode: 'VIDEO',
            numFaces: 1,
            outputFaceBlendshapes: true,
            minFaceDetectionConfidence: 0.4,
            minFacePresenceConfidence: 0.4,
            minTrackingConfidence: 0.4,
          }),
        ]);

        if (handRes.status === 'fulfilled') {
          this.handLandmarker = handRes.value;
          this.state.handsReady = true;
        }
        if (poseRes.status === 'fulfilled') {
          this.poseLandmarker = poseRes.value;
          this.state.poseReady = true;
        }
        if (faceRes.status === 'fulfilled') {
          this.faceLandmarker = faceRes.value;
          this.state.faceReady = true;
        }

        if (!this.state.handsReady) {
          throw new Error('HandLandmarker failed to initialize.');
        }

        this.state.ready = true;
        this.state.loading = false;
        this.state.error = null;
        return this.getState();
      } catch (err) {
        this.state.ready = false;
        this.state.loading = false;
        this.state.error = err instanceof Error ? err.message : 'Failed to initialize MediaPipe Vision.';
        this.initPromise = null;
        return this.getState();
      }
    })();

    return this.initPromise;
  }

  public detectFrame(
    video: HTMLVideoElement,
    timestampMs: number,
    frameIndex: number
  ): RawDetectionResult {
    let leftHand: LandmarkPoint[] | null = null;
    let rightHand: LandmarkPoint[] | null = null;
    let poseUpperBody: LandmarkPoint[] | null = this.cachedPose;
    let faceLandmarks: LandmarkPoint[] | null = this.cachedFace;
    let blendshapes: Record<string, number> = { ...this.cachedBlendshapes };

    const roundedTs = Math.max(1, Math.round(timestampMs));

    if (this.handLandmarker) {
      try {
        const handTs = Math.max(this.lastHandTs + 1, roundedTs);
        this.lastHandTs = handTs;
        const handOut = this.handLandmarker.detectForVideo(video, handTs);
        const count = handOut.landmarks?.length || 0;

        // Process both hands independently and maintain deterministic Left / Right ordering
        for (let i = 0; i < count; i++) {
          const pts = handOut.landmarks[i].map((p) => ({ x: p.x, y: p.y, z: p.z }));
          const rawLabel = handOut.handednesses?.[i]?.[0]?.categoryName || '';

          if (rawLabel === 'Left') {
            if (!leftHand) {
              leftHand = pts;
            } else if (!rightHand) {
              rightHand = pts;
            }
          } else if (rawLabel === 'Right') {
            if (!rightHand) {
              rightHand = pts;
            } else if (!leftHand) {
              leftHand = pts;
            }
          } else {
            // Fallback spatial separation by wrist x-position if handedness label is missing
            if (!leftHand && (!rightHand || pts[0].x >= rightHand[0].x)) {
              leftHand = pts;
            } else if (!rightHand) {
              rightHand = pts;
            }
          }
        }
      } catch {
        // Keep hand frame null rather than failing pose/face or throwing out loop
      }
    }

    // Run pose & face on alternating frames to keep hand tracking responsiveness high
    const runSecondary = frameIndex % 2 === 0;

    if (this.poseLandmarker && runSecondary) {
      try {
        const poseTs = Math.max(this.lastPoseTs + 1, roundedTs);
        this.lastPoseTs = poseTs;
        const poseOut = this.poseLandmarker.detectForVideo(video, poseTs);
        poseUpperBody = poseOut.landmarks?.[0]
          ? poseOut.landmarks[0].map((p) => ({
              x: p.x,
              y: p.y,
              z: p.z,
              visibility: p.visibility,
            }))
          : null;
        this.cachedPose = poseUpperBody;
      } catch {
        // Ignore transient pose error
      }
    }

    if (this.faceLandmarker && runSecondary) {
      try {
        const faceTs = Math.max(this.lastFaceTs + 1, roundedTs);
        this.lastFaceTs = faceTs;
        const faceOut = this.faceLandmarker.detectForVideo(video, faceTs);
        faceLandmarks = faceOut.faceLandmarks?.[0]
          ? faceOut.faceLandmarks[0].map((p) => ({ x: p.x, y: p.y, z: p.z }))
          : null;
        const nextBlend: Record<string, number> = {};
        const cats = faceOut.faceBlendshapes?.[0]?.categories;
        if (cats) {
          for (const c of cats) {
            nextBlend[c.categoryName] = c.score;
          }
        }
        blendshapes = nextBlend;
        this.cachedFace = faceLandmarks;
        this.cachedBlendshapes = nextBlend;
      } catch {
        // Ignore transient face error
      }
    }

    const faceInput: FacialInput | null =
      faceLandmarks || Object.keys(blendshapes).length > 0
        ? { faceLandmarks, blendshapes }
        : null;

    const { featureVector176, presenceMask } = extractFeatureVector176({
      leftHand,
      rightHand,
      poseLandmarks: poseUpperBody,
      face: faceInput,
    });

    const frame: MultimodalFrame = {
      frameIndex,
      timestampMs: roundedTs,
      featureVector176,
      presenceMask,
      leftHandDetected: presenceMask[0] === 1,
      rightHandDetected: presenceMask[1] === 1,
      poseDetected: presenceMask[2] === 1,
      faceDetected: presenceMask[3] === 1,
    };

    return {
      leftHand,
      rightHand,
      poseUpperBody,
      faceLandmarks,
      blendshapes,
      frame,
    };
  }
}

export const mediapipeEngine = new MultimodalMediaPipeEngine();

let snapshotCanvas: HTMLCanvasElement | null = null;

/**
 * Captures a lightweight resized JPEG snapshot from a video element for visual multimodal inference.
 */
export function captureVideoSnapshotBase64(
  video: HTMLVideoElement,
  maxWidth = 384,
  quality = 0.72
): string | null {
  if (!video || video.readyState < 2 || !video.videoWidth || !video.videoHeight) {
    return null;
  }
  const scale = Math.min(1, maxWidth / video.videoWidth);
  const w = Math.max(64, Math.round(video.videoWidth * scale));
  const h = Math.max(64, Math.round(video.videoHeight * scale));

  if (!snapshotCanvas) {
    snapshotCanvas = document.createElement('canvas');
  }
  snapshotCanvas.width = w;
  snapshotCanvas.height = h;
  const ctx = snapshotCanvas.getContext('2d');
  if (!ctx) return null;
  ctx.drawImage(video, 0, 0, w, h);
  return snapshotCanvas.toDataURL('image/jpeg', quality);
}

export function drawMultimodalOverlay(
  canvas: HTMLCanvasElement,
  detection: RawDetectionResult,
  options: { mirrored?: boolean; showPose?: boolean; showFace?: boolean } = {}
): void {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const mapX = (x: number) => (options.mirrored ? (1 - x) * w : x * w);
  const mapY = (y: number) => y * h;

  // Draw Upper-Body Pose
  if (options.showPose !== false && detection.poseUpperBody && detection.poseUpperBody.length > 16) {
    const pose = detection.poseUpperBody;
    ctx.strokeStyle = 'rgba(129, 140, 248, 0.55)';
    ctx.lineWidth = 2;
    for (const [a, b] of UPPER_POSE_CONNECTIONS) {
      const pa = pose[a];
      const pb = pose[b];
      if (!pa || !pb) continue;
      ctx.beginPath();
      ctx.moveTo(mapX(pa.x), mapY(pa.y));
      ctx.lineTo(mapX(pb.x), mapY(pb.y));
      ctx.stroke();
    }
    ctx.fillStyle = '#818cf8';
    for (const idx of [0, 11, 12, 13, 14, 15, 16]) {
      const pt = pose[idx];
      if (!pt) continue;
      ctx.beginPath();
      ctx.arc(mapX(pt.x), mapY(pt.y), 3.5, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Draw key Facial non-manual cue landmarks (brows, eyes, mouth)
  if (options.showFace !== false && detection.faceLandmarks && detection.faceLandmarks.length >= 468) {
    const face = detection.faceLandmarks;
    const keyFaceIndices = [105, 66, 334, 296, 159, 145, 386, 374, 61, 291, 13, 14, 1];
    ctx.fillStyle = 'rgba(251, 191, 36, 0.8)';
    for (const idx of keyFaceIndices) {
      const pt = face[idx];
      if (!pt) continue;
      ctx.beginPath();
      ctx.arc(mapX(pt.x), mapY(pt.y), 2.2, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  const drawHand = (pts: LandmarkPoint[] | null, color: string, tag: string) => {
    if (!pts || pts.length !== 21) return;
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.4;
    for (const [a, b] of HAND_CONNECTIONS) {
      ctx.beginPath();
      ctx.moveTo(mapX(pts[a].x), mapY(pts[a].y));
      ctx.lineTo(mapX(pts[b].x), mapY(pts[b].y));
      ctx.stroke();
    }
    for (let i = 0; i < pts.length; i++) {
      ctx.fillStyle = i === 0 ? '#ffffff' : color;
      ctx.beginPath();
      ctx.arc(mapX(pts[i].x), mapY(pts[i].y), i === 0 ? 5 : 3.2, 0, Math.PI * 2);
      ctx.fill();
    }
    // Label L / R hand cleanly near wrist
    const wx = mapX(pts[0].x);
    const wy = mapY(pts[0].y) + 18;
    ctx.font = '600 11px "JetBrains Mono", monospace';
    ctx.fillStyle = '#070b14';
    ctx.fillRect(wx - 12, wy - 11, 24, 15);
    ctx.fillStyle = color;
    ctx.fillText(tag, wx - 8, wy);
  };

  drawHand(detection.leftHand, '#38bdf8', 'L');
  drawHand(detection.rightHand, '#c084fc', 'R');
}
