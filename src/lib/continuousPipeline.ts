import type { MultimodalFrame } from '../types/ishara';

/**
 * Computes frame-to-frame Euclidean landmark motion energy across the hand subspace [0..125]
 * of the 176-dim feature vector. Used for deterministic Stage 2 sign boundary segmentation.
 */
export function computeHandMotionEnergy(prev: MultimodalFrame | null, curr: MultimodalFrame): number {
  if (!prev) return 0;
  let sumSq = 0;
  let activeDims = 0;

  // Left hand articulation [0..62]
  if (curr.leftHandDetected && prev.leftHandDetected) {
    for (let i = 0; i < 63; i++) {
      const d = curr.featureVector176[i] - prev.featureVector176[i];
      sumSq += d * d;
      activeDims++;
    }
  }
  // Right hand articulation [63..125]
  if (curr.rightHandDetected && prev.rightHandDetected) {
    for (let i = 63; i < 126; i++) {
      const d = curr.featureVector176[i] - prev.featureVector176[i];
      sumSq += d * d;
      activeDims++;
    }
  }
  // Upper-body pose arm/wrist trajectory [126..149]
  if (curr.poseDetected && prev.poseDetected) {
    for (let i = 126; i < 150; i++) {
      const d = curr.featureVector176[i] - prev.featureVector176[i];
      sumSq += d * d;
      activeDims++;
    }
  }

  if (activeDims === 0) return 0;
  return Number(Math.sqrt(sumSq / activeDims).toFixed(4));
}

export interface SlidingWindowSegment {
  segmentId: string;
  startFrame: number;
  endFrame: number;
  startMs: number;
  endMs: number;
  meanMotionEnergy: number;
  frameCount: number;
}

/**
 * Stage 2 boundary detector: groups contiguous active signing frames separated by
 * low-motion hold/rest intervals or hand-absence gaps.
 */
export function segmentSigningWindows(
  frames: MultimodalFrame[],
  motionThreshold = 0.035,
  minFrames = 6
): SlidingWindowSegment[] {
  const segments: SlidingWindowSegment[] = [];
  let activeStart: number | null = null;
  let energySum = 0;

  for (let i = 0; i < frames.length; i++) {
    const f = frames[i];
    const hasHands = f.leftHandDetected || f.rightHandDetected;
    const energy = i > 0 ? computeHandMotionEnergy(frames[i - 1], f) : 0;
    const isActive = hasHands && (energy >= motionThreshold || activeStart !== null);

    if (isActive && hasHands) {
      if (activeStart === null) {
        activeStart = i;
        energySum = energy;
      } else {
        energySum += energy;
        // Close segment on prolonged near-zero hold after enough frames
        if (i - activeStart >= minFrames && energy < motionThreshold * 0.45) {
          const count = i - activeStart + 1;
          segments.push({
            segmentId: `SEG-${segments.length + 1}`,
            startFrame: activeStart,
            endFrame: i,
            startMs: frames[activeStart].timestampMs,
            endMs: f.timestampMs,
            meanMotionEnergy: Number((energySum / count).toFixed(4)),
            frameCount: count,
          });
          activeStart = null;
          energySum = 0;
        }
      }
    } else if (activeStart !== null) {
      const count = i - activeStart;
      if (count >= minFrames) {
        segments.push({
          segmentId: `SEG-${segments.length + 1}`,
          startFrame: activeStart,
          endFrame: i - 1,
          startMs: frames[activeStart].timestampMs,
          endMs: frames[i - 1].timestampMs,
          meanMotionEnergy: Number((energySum / count).toFixed(4)),
          frameCount: count,
        });
      }
      activeStart = null;
      energySum = 0;
    }
  }

  if (activeStart !== null && frames.length - activeStart >= minFrames) {
    const count = frames.length - activeStart;
    segments.push({
      segmentId: `SEG-${segments.length + 1}`,
      startFrame: activeStart,
      endFrame: frames.length - 1,
      startMs: frames[activeStart].timestampMs,
      endMs: frames[frames.length - 1].timestampMs,
      meanMotionEnergy: Number((energySum / count).toFixed(4)),
      frameCount: count,
    });
  }

  return segments;
}

/**
 * Inspects Stage 1 facial non-manual cues from the 176-dim vector:
 * [150] browInnerUp, [157] jawOpen, [164] headPitch, [165] headYaw
 */
export function extractNonManualGrammaticalCues(frames: MultimodalFrame[]): {
  interrogativeBrowRaise: boolean;
  headShakeNegationPattern: boolean;
  headNodDetected: boolean;
} {
  if (frames.length === 0) {
    return { interrogativeBrowRaise: false, headShakeNegationPattern: false, headNodDetected: false };
  }

  let maxBrow = 0;
  let yawSignFlips = 0;
  let pitchSignFlips = 0;
  let prevYawSign = 0;
  let prevPitchSign = 0;

  for (const f of frames) {
    if (!f.faceDetected) continue;
    const brow = f.featureVector176[150];
    const pitch = f.featureVector176[164];
    const yaw = f.featureVector176[165];
    if (brow > maxBrow) maxBrow = brow;

    const yawSign = Math.abs(yaw) > 0.08 ? Math.sign(yaw) : 0;
    if (yawSign !== 0 && prevYawSign !== 0 && yawSign !== prevYawSign) yawSignFlips++;
    if (yawSign !== 0) prevYawSign = yawSign;

    const pitchSign = Math.abs(pitch) > 0.08 ? Math.sign(pitch) : 0;
    if (pitchSign !== 0 && prevPitchSign !== 0 && pitchSign !== prevPitchSign) pitchSignFlips++;
    if (pitchSign !== 0) prevPitchSign = pitchSign;
  }

  return {
    interrogativeBrowRaise: maxBrow > 0.35,
    headShakeNegationPattern: yawSignFlips >= 2,
    headNodDetected: pitchSignFlips >= 2,
  };
}

export type GestureCycleState = 'IDLE' | 'SIGNING_ACTIVE' | 'COOLDOWN';

export interface GestureCompletionConfig {
  startEnergyThreshold?: number;
  settleEnergyThreshold?: number;
  minActiveFrames?: number;
  maxActiveFrames?: number;
  settleFramesRequired?: number;
  holdFramesRequired?: number;
  cooldownMs?: number;
}

/**
 * Stateful temporal gesture completion detector with short cooldown.
 * Triggers once per completed dynamic gesture OR steady static hand pose hold,
 * preventing frame-by-frame duplicate recognition spam while staying responsive.
 */
export class GestureCompletionTracker {
  private state: GestureCycleState = 'IDLE';
  private activeFrames: MultimodalFrame[] = [];
  private staticHoldFrames: MultimodalFrame[] = [];
  private prevFrame: MultimodalFrame | null = null;
  private startStreak = 0;
  private settleStreak = 0;
  private cooldownUntilMs = 0;

  private readonly startThreshold: number;
  private readonly settleThreshold: number;
  private readonly minActiveFrames: number;
  private readonly maxActiveFrames: number;
  private readonly settleFramesRequired: number;
  private readonly holdFramesRequired: number;
  private cooldownMs: number;

  constructor(config: GestureCompletionConfig = {}) {
    this.startThreshold = config.startEnergyThreshold ?? 0.014;
    this.settleThreshold = config.settleEnergyThreshold ?? 0.011;
    this.minActiveFrames = config.minActiveFrames ?? 5;
    this.maxActiveFrames = config.maxActiveFrames ?? 32;
    this.settleFramesRequired = config.settleFramesRequired ?? 3;
    this.holdFramesRequired = config.holdFramesRequired ?? 8;
    this.cooldownMs = config.cooldownMs ?? 800;
  }

  public setCooldownMs(ms: number): void {
    this.cooldownMs = Math.max(400, Math.min(5000, ms));
  }

  public reset(): void {
    this.state = 'IDLE';
    this.activeFrames = [];
    this.staticHoldFrames = [];
    this.prevFrame = null;
    this.startStreak = 0;
    this.settleStreak = 0;
    this.cooldownUntilMs = 0;
  }

  public getStatus(): {
    state: GestureCycleState;
    activeFrameCount: number;
    cooldownRemainingMs: number;
  } {
    return {
      state: this.state,
      activeFrameCount:
        this.state === 'SIGNING_ACTIVE' ? this.activeFrames.length : this.staticHoldFrames.length,
      cooldownRemainingMs:
        this.state === 'COOLDOWN' ? Math.max(0, Math.round(this.cooldownUntilMs - performance.now())) : 0,
    };
  }

  public pushFrame(
    frame: MultimodalFrame,
    nowMs = frame.timestampMs
  ): { completedSequence: MultimodalFrame[] | null; state: GestureCycleState; motionEnergy: number } {
    const energy = computeHandMotionEnergy(this.prevFrame, frame);
    this.prevFrame = frame;
    const handsPresent = frame.leftHandDetected || frame.rightHandDetected;

    if (this.state === 'COOLDOWN') {
      if (nowMs >= this.cooldownUntilMs) {
        this.state = 'IDLE';
        this.startStreak = 0;
        this.settleStreak = 0;
        this.staticHoldFrames = [];
      } else {
        return { completedSequence: null, state: 'COOLDOWN', motionEnergy: energy };
      }
    }

    if (this.state === 'IDLE') {
      if (!handsPresent) {
        this.startStreak = 0;
        this.activeFrames = [];
        this.staticHoldFrames = [];
        return { completedSequence: null, state: this.state, motionEnergy: energy };
      }

      if (energy >= this.startThreshold) {
        // Retain up to 4 pre-motion origin frames (e.g., chin/chest contact before outward sweep)
        if (this.activeFrames.length === 0 && this.staticHoldFrames.length > 0) {
          this.activeFrames.push(...this.staticHoldFrames.slice(-4));
        }
        this.staticHoldFrames = [];
        this.startStreak++;
        this.activeFrames.push(frame);
        if (this.startStreak >= 2) {
          this.state = 'SIGNING_ACTIVE';
          this.settleStreak = 0;
        }
      } else {
        this.startStreak = 0;
        this.activeFrames = [];
        this.staticHoldFrames.push(frame);
        if (this.staticHoldFrames.length >= this.holdFramesRequired) {
          const completed = [...this.staticHoldFrames];
          this.staticHoldFrames = [];
          this.state = 'COOLDOWN';
          this.cooldownUntilMs = nowMs + this.cooldownMs;
          return { completedSequence: completed, state: 'COOLDOWN', motionEnergy: energy };
        }
      }
      return { completedSequence: null, state: this.state, motionEnergy: energy };
    }

    // SIGNING_ACTIVE
    if (handsPresent) {
      this.activeFrames.push(frame);
      if (energy < this.settleThreshold) {
        this.settleStreak++;
      } else {
        this.settleStreak = 0;
      }
    } else {
      this.settleStreak += 2;
    }

    const reachedMin = this.activeFrames.length >= this.minActiveFrames;
    const settled = reachedMin && this.settleStreak >= this.settleFramesRequired;
    const hitMax = this.activeFrames.length >= this.maxActiveFrames;

    if (settled || hitMax) {
      const completed = [...this.activeFrames];
      this.activeFrames = [];
      this.staticHoldFrames = [];
      this.startStreak = 0;
      this.settleStreak = 0;
      this.state = 'COOLDOWN';
      this.cooldownUntilMs = nowMs + this.cooldownMs;
      return { completedSequence: completed, state: 'COOLDOWN', motionEnergy: energy };
    }

    // Abort short accidental jitter if hands disappeared before minActiveFrames
    if (!handsPresent && this.settleStreak >= 5 && !reachedMin) {
      this.activeFrames = [];
      this.staticHoldFrames = [];
      this.startStreak = 0;
      this.settleStreak = 0;
      this.state = 'IDLE';
    }

    return { completedSequence: null, state: this.state, motionEnergy: energy };
  }
}

