import type { LandmarkPoint } from '../types/ishara';

/**
 * ISHARA 176-Dimensional Multimodal Feature Vector Specification
 *
 * Exact deterministic layout (total = 176 float32 values):
 *   [0 .. 62]    (63) : Left Hand  - 21 landmarks x (x, y, z), wrist-centered & palm-scale normalized
 *   [63 .. 125]  (63) : Right Hand - 21 landmarks x (x, y, z), wrist-centered & palm-scale normalized
 *   [126 .. 149] (24) : Upper-Body Pose - 8 landmarks x (x, y, z), shoulder-midpoint centered & width-scaled
 *                       (Nose[0], L-Shoulder[11], R-Shoulder[12], L-Elbow[13], R-Elbow[14],
 *                        L-Wrist[15], R-Wrist[16], Mid-Shoulder-Anchor)
 *   [150 .. 171] (22) : Facial Expression & Non-Manual Grammatical Features:
 *                       14 blendshapes (browInnerUp, browDownL/R, eyeBlinkL/R, eyeWideL/R,
 *                       jawOpen, mouthSmileL/R, mouthFrownL/R, mouthPucker, cheekPuff)
 *                       + 3 head orientation cues (pitch, yaw, roll)
 *                       + 5 facial geometric ratios (mouthAspect, browLiftL/R, eyeOpenL/R)
 *   [172 .. 175] (4)  : Modality Presence Masks [leftHand, rightHand, pose, face] in {0, 1}
 */

export const FEATURE_DIMENSION = 176 as const;

export const FEATURE_RANGES = {
  leftHand: { start: 0, length: 63 },
  rightHand: { start: 63, length: 63 },
  upperPose: { start: 126, length: 24 },
  facialFeatures: { start: 150, length: 22 },
  presenceMasks: { start: 172, length: 4 },
} as const;

export const HAND_LANDMARK_COUNT = 21;
export const UPPER_POSE_INDICES = [0, 11, 12, 13, 14, 15, 16] as const;

export const BLENDSHAPE_KEYS = [
  'browInnerUp',
  'browDownLeft',
  'browDownRight',
  'eyeBlinkLeft',
  'eyeBlinkRight',
  'eyeWideLeft',
  'eyeWideRight',
  'jawOpen',
  'mouthSmileLeft',
  'mouthSmileRight',
  'mouthFrownLeft',
  'mouthFrownRight',
  'mouthPucker',
  'cheekPuff',
] as const;

export function isValidLandmarkPoint(pt: unknown): pt is LandmarkPoint {
  if (!pt || typeof pt !== 'object') return false;
  const candidate = pt as Record<string, unknown>;
  return (
    typeof candidate.x === 'number' &&
    Number.isFinite(candidate.x) &&
    typeof candidate.y === 'number' &&
    Number.isFinite(candidate.y) &&
    typeof candidate.z === 'number' &&
    Number.isFinite(candidate.z)
  );
}

function normalizeHand21(landmarks: LandmarkPoint[] | null | undefined): {
  values: number[];
  present: boolean;
} {
  if (!landmarks || landmarks.length !== HAND_LANDMARK_COUNT) {
    return { values: new Array(63).fill(0), present: false };
  }

  for (const pt of landmarks) {
    if (!isValidLandmarkPoint(pt)) {
      return { values: new Array(63).fill(0), present: false };
    }
  }

  const wrist = landmarks[0];
  const middleMcp = landmarks[9];
  const dx = middleMcp.x - wrist.x;
  const dy = middleMcp.y - wrist.y;
  const dz = middleMcp.z - wrist.z;
  const palmScale = Math.max(Math.hypot(dx, dy, dz), 1e-4);

  const values: number[] = [];
  for (let i = 0; i < HAND_LANDMARK_COUNT; i++) {
    const pt = landmarks[i];
    values.push(
      Number(((pt.x - wrist.x) / palmScale).toFixed(5)),
      Number(((pt.y - wrist.y) / palmScale).toFixed(5)),
      Number(((pt.z - wrist.z) / palmScale).toFixed(5))
    );
  }
  return { values, present: true };
}

function normalizeUpperPose(poseLandmarks: LandmarkPoint[] | null | undefined): {
  values: number[];
  present: boolean;
} {
  if (!poseLandmarks || poseLandmarks.length < 17) {
    return { values: new Array(24).fill(0), present: false };
  }

  const lShoulder = poseLandmarks[11];
  const rShoulder = poseLandmarks[12];
  if (!isValidLandmarkPoint(lShoulder) || !isValidLandmarkPoint(rShoulder)) {
    return { values: new Array(24).fill(0), present: false };
  }

  const midX = (lShoulder.x + rShoulder.x) / 2;
  const midY = (lShoulder.y + rShoulder.y) / 2;
  const midZ = (lShoulder.z + rShoulder.z) / 2;
  const shoulderWidth = Math.max(
    Math.hypot(lShoulder.x - rShoulder.x, lShoulder.y - rShoulder.y, lShoulder.z - rShoulder.z),
    1e-4
  );

  const values: number[] = [];
  for (const idx of UPPER_POSE_INDICES) {
    const pt = poseLandmarks[idx];
    if (!isValidLandmarkPoint(pt)) {
      values.push(0, 0, 0);
    } else {
      values.push(
        Number(((pt.x - midX) / shoulderWidth).toFixed(5)),
        Number(((pt.y - midY) / shoulderWidth).toFixed(5)),
        Number(((pt.z - midZ) / shoulderWidth).toFixed(5))
      );
    }
  }
  // 8th slot: raw shoulder-width & midpoint vertical anchor relative to frame center
  values.push(
    Number((midX - 0.5).toFixed(5)),
    Number((midY - 0.5).toFixed(5)),
    Number(shoulderWidth.toFixed(5))
  );

  return { values, present: true };
}

export interface FacialInput {
  blendshapes?: Record<string, number> | null;
  headPose?: { pitch: number; yaw: number; roll: number } | null;
  faceLandmarks?: LandmarkPoint[] | null;
}

function extractFacialFeatures(face: FacialInput | null | undefined): {
  values: number[];
  present: boolean;
} {
  const hasBlendshapes = Boolean(face?.blendshapes && Object.keys(face.blendshapes).length > 0);
  const hasLandmarks = Boolean(face?.faceLandmarks && face.faceLandmarks.length >= 468);

  if (!hasBlendshapes && !hasLandmarks) {
    return { values: new Array(22).fill(0), present: false };
  }

  const values: number[] = [];

  // 14 blendshape channels
  for (const key of BLENDSHAPE_KEYS) {
    const raw = face?.blendshapes?.[key];
    const safeVal = typeof raw === 'number' && Number.isFinite(raw) ? Math.min(1, Math.max(0, raw)) : 0;
    values.push(Number(safeVal.toFixed(5)));
  }

  // 3 head orientation cues (pitch, yaw, roll) normalized to [-1, 1]
  if (face?.headPose) {
    values.push(
      Number(Math.max(-1, Math.min(1, face.headPose.pitch)).toFixed(5)),
      Number(Math.max(-1, Math.min(1, face.headPose.yaw)).toFixed(5)),
      Number(Math.max(-1, Math.min(1, face.headPose.roll)).toFixed(5))
    );
  } else if (hasLandmarks && face?.faceLandmarks) {
    const nose = face.faceLandmarks[1];
    const leftCheek = face.faceLandmarks[234];
    const rightCheek = face.faceLandmarks[454];
    const forehead = face.faceLandmarks[10];
    const chin = face.faceLandmarks[152];
    if (
      isValidLandmarkPoint(nose) &&
      isValidLandmarkPoint(leftCheek) &&
      isValidLandmarkPoint(rightCheek) &&
      isValidLandmarkPoint(forehead) &&
      isValidLandmarkPoint(chin)
    ) {
      const faceW = Math.max(Math.hypot(rightCheek.x - leftCheek.x, rightCheek.y - leftCheek.y), 1e-4);
      const faceH = Math.max(Math.hypot(chin.x - forehead.x, chin.y - forehead.y), 1e-4);
      const yaw = (nose.x - (leftCheek.x + rightCheek.x) / 2) / faceW;
      const pitch = (nose.y - (forehead.y + chin.y) / 2) / faceH;
      const roll = Math.atan2(rightCheek.y - leftCheek.y, rightCheek.x - leftCheek.x) / Math.PI;
      values.push(Number(pitch.toFixed(5)), Number(yaw.toFixed(5)), Number(roll.toFixed(5)));
    } else {
      values.push(0, 0, 0);
    }
  } else {
    values.push(0, 0, 0);
  }

  // 5 geometric ratios from facial landmarks if present
  if (hasLandmarks && face?.faceLandmarks) {
    const lm = face.faceLandmarks;
    const upperLip = lm[13];
    const lowerLip = lm[14];
    const mouthL = lm[61];
    const mouthR = lm[291];
    const browL = lm[105];
    const eyeTopL = lm[159];
    const eyeBotL = lm[145];
    const browR = lm[334];
    const eyeTopR = lm[386];
    const eyeBotR = lm[374];

    const mouthW =
      isValidLandmarkPoint(mouthL) && isValidLandmarkPoint(mouthR)
        ? Math.max(Math.hypot(mouthR.x - mouthL.x, mouthR.y - mouthL.y), 1e-4)
        : 1;
    const mouthAspect =
      isValidLandmarkPoint(upperLip) && isValidLandmarkPoint(lowerLip)
        ? Math.hypot(lowerLip.x - upperLip.x, lowerLip.y - upperLip.y) / mouthW
        : 0;
    const browLiftL =
      isValidLandmarkPoint(browL) && isValidLandmarkPoint(eyeTopL)
        ? (eyeTopL.y - browL.y) / mouthW
        : 0;
    const browLiftR =
      isValidLandmarkPoint(browR) && isValidLandmarkPoint(eyeTopR)
        ? (eyeTopR.y - browR.y) / mouthW
        : 0;
    const eyeOpenL =
      isValidLandmarkPoint(eyeTopL) && isValidLandmarkPoint(eyeBotL)
        ? Math.hypot(eyeBotL.x - eyeTopL.x, eyeBotL.y - eyeTopL.y) / mouthW
        : 0;
    const eyeOpenR =
      isValidLandmarkPoint(eyeTopR) && isValidLandmarkPoint(eyeBotR)
        ? Math.hypot(eyeBotR.x - eyeTopR.x, eyeBotR.y - eyeTopR.y) / mouthW
        : 0;

    values.push(
      Number(mouthAspect.toFixed(5)),
      Number(browLiftL.toFixed(5)),
      Number(browLiftR.toFixed(5)),
      Number(eyeOpenL.toFixed(5)),
      Number(eyeOpenR.toFixed(5))
    );
  } else {
    values.push(0, 0, 0, 0, 0);
  }

  return { values, present: true };
}

export function extractFeatureVector176(input: {
  leftHand?: LandmarkPoint[] | null;
  rightHand?: LandmarkPoint[] | null;
  poseLandmarks?: LandmarkPoint[] | null;
  face?: FacialInput | null;
}): {
  featureVector176: number[];
  presenceMask: [number, number, number, number];
} {
  const left = normalizeHand21(input.leftHand);
  const right = normalizeHand21(input.rightHand);
  const pose = normalizeUpperPose(input.poseLandmarks);
  const face = extractFacialFeatures(input.face);

  const presenceMask: [number, number, number, number] = [
    left.present ? 1 : 0,
    right.present ? 1 : 0,
    pose.present ? 1 : 0,
    face.present ? 1 : 0,
  ];

  const featureVector176 = [
    ...left.values,
    ...right.values,
    ...pose.values,
    ...face.values,
    ...presenceMask,
  ];

  return { featureVector176, presenceMask };
}

export function validateFeatureVector176(vec: unknown): {
  valid: boolean;
  error?: string;
} {
  if (!Array.isArray(vec)) {
    return { valid: false, error: 'Feature vector must be an array' };
  }
  if (vec.length !== FEATURE_DIMENSION) {
    return {
      valid: false,
      error: `Expected ${FEATURE_DIMENSION} features, received ${vec.length}`,
    };
  }
  for (let i = 0; i < vec.length; i++) {
    const val = vec[i];
    if (typeof val !== 'number' || !Number.isFinite(val)) {
      return { valid: false, error: `Non-finite value at index ${i}` };
    }
    if (Math.abs(val) > 1000) {
      return { valid: false, error: `Out-of-range landmark feature at index ${i}` };
    }
  }
  for (let m = FEATURE_RANGES.presenceMasks.start; m < FEATURE_DIMENSION; m++) {
    if (vec[m] !== 0 && vec[m] !== 1) {
      return { valid: false, error: `Presence mask at index ${m} must be 0 or 1` };
    }
  }
  return { valid: true };
}
