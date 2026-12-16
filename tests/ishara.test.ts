import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {
  extractFeatureVector176,
  FEATURE_DIMENSION,
  validateFeatureVector176,
} from '../src/lib/featureSchema176';
import {
  extractNonManualGrammaticalCues,
  GestureCompletionTracker,
  segmentSigningWindows,
} from '../src/lib/continuousPipeline';
import { normalizeMongoUri, validateSafeMongoUri } from '../server/config';
import { summarizeHandPostureFromFrames } from '../server/geminiRecognizer';
import { EVERYDAY_ISL_GESTURES } from '../server/islTaxonomy';
import { evaluateDiskModelManifest } from '../server/modelInspector';
import {
  containsUnsafeMongoOperators,
  hashPasswordScrypt,
  issueAdminToken,
  verifyAdminToken,
  verifyPasswordScrypt,
} from '../server/security';
import { buildSignerIndependentSplit } from '../server/splitEvaluation';
import type { DatasetSampleRecord, LandmarkPoint, MultimodalFrame } from '../src/types/ishara';

function makeHand(offsetX: number): LandmarkPoint[] {
  return Array.from({ length: 21 }, (_, idx) => ({
    x: offsetX + idx * 0.005,
    y: 0.4 + (idx % 5) * 0.01,
    z: -0.02,
  }));
}

test('176-dim multimodal extraction encodes both hands independently with exact presence masks', () => {
  const left = makeHand(0.2);
  const right = makeHand(0.7);
  const { featureVector176, presenceMask } = extractFeatureVector176({
    leftHand: left,
    rightHand: right,
    poseLandmarks: null,
    face: null,
  });

  assert.equal(featureVector176.length, FEATURE_DIMENSION);
  assert.deepEqual(presenceMask, [1, 1, 0, 0]);
  assert.deepEqual(featureVector176.slice(172, 176), [1, 1, 0, 0]);
  assert.equal(validateFeatureVector176(featureVector176).valid, true);
});

test('176-dim validation rejects malformed dimensions or invalid presence masks', () => {
  assert.equal(validateFeatureVector176([1, 2, 3]).valid, false);
  const badMask = new Array(176).fill(0);
  badMask[172] = 0.5;
  assert.equal(validateFeatureVector176(badMask).valid, false);
});

test('Stage 2 motion segmentation detects active signing intervals and non-manual cues', () => {
  const frames: MultimodalFrame[] = [];
  for (let i = 0; i < 12; i++) {
    const left = makeHand(0.2).map((pt, idx) =>
      idx > 4 ? { ...pt, y: pt.y + i * 0.015 } : pt
    );
    const { featureVector176, presenceMask } = extractFeatureVector176({
      leftHand: left,
      rightHand: null,
      poseLandmarks: null,
      face: {
        blendshapes: { browInnerUp: i > 4 ? 0.65 : 0.1 },
        headPose: { pitch: 0, yaw: i % 2 === 0 ? 0.15 : -0.15, roll: 0 },
      },
    });
    frames.push({
      frameIndex: i,
      timestampMs: i * 40,
      featureVector176,
      presenceMask,
      leftHandDetected: true,
      rightHandDetected: false,
      poseDetected: false,
      faceDetected: true,
    });
  }

  const segments = segmentSigningWindows(frames, 0.01, 5);
  assert.ok(segments.length >= 1);

  const cues = extractNonManualGrammaticalCues(frames);
  assert.equal(cues.interrogativeBrowRaise, true);
  assert.equal(cues.headShakeNegationPattern, true);
});

test('GestureCompletionTracker emits one completed sequence per gesture and enforces cooldown', () => {
  const tracker = new GestureCompletionTracker({
    startEnergyThreshold: 0.01,
    settleEnergyThreshold: 0.008,
    minActiveFrames: 6,
    settleFramesRequired: 3,
    cooldownMs: 1000,
  });

  const buildFrame = (idx: number, delta: number): MultimodalFrame => {
    const left = makeHand(0.2).map((pt, ptIdx) =>
      ptIdx > 4 ? { ...pt, y: pt.y + delta } : pt
    );
    const { featureVector176, presenceMask } = extractFeatureVector176({
      leftHand: left,
      rightHand: null,
      poseLandmarks: null,
      face: null,
    });
    return {
      frameIndex: idx,
      timestampMs: idx * 50,
      featureVector176,
      presenceMask,
      leftHandDetected: true,
      rightHandDetected: false,
      poseDetected: false,
      faceDetected: false,
    };
  };

  let completions: MultimodalFrame[][] = [];
  // Baseline + 5 dynamic motion frames
  for (let i = 0; i < 6; i++) {
    const res = tracker.pushFrame(buildFrame(i, i * 0.03), i * 50);
    if (res.completedSequence) completions.push(res.completedSequence);
  }
  assert.equal(completions.length, 0);

  // Settle/hold frames trigger completion and move tracker to COOLDOWN
  for (let i = 6; i < 12; i++) {
    const res = tracker.pushFrame(buildFrame(i, 0.15), i * 50);
    if (res.completedSequence) completions.push(res.completedSequence);
  }
  assert.equal(completions.length, 1);
  assert.ok(completions[0].length >= 6);
  assert.equal(tracker.getStatus().state, 'COOLDOWN');

  // Immediate motion within cooldown window must NOT trigger a second completion
  for (let i = 12; i < 20; i++) {
    const res = tracker.pushFrame(buildFrame(i, (i - 12) * 0.04), i * 50);
    if (res.completedSequence) completions.push(res.completedSequence);
  }
  assert.equal(completions.length, 1);

  // After cooldownMs (1000ms) elapses, tracker returns to IDLE
  const afterCooldown = tracker.pushFrame(buildFrame(20, 0), 2500);
  assert.equal(afterCooldown.state, 'IDLE');
});

test('GestureCompletionTracker triggers once on steady static hand pose and honors cooldown', () => {
  const tracker = new GestureCompletionTracker({
    holdFramesRequired: 6,
    cooldownMs: 800,
  });

  const makeStaticFrame = (idx: number): MultimodalFrame => {
    const right = makeHand(0.65);
    const { featureVector176, presenceMask } = extractFeatureVector176({
      leftHand: null,
      rightHand: right,
      poseLandmarks: null,
      face: null,
    });
    return {
      frameIndex: idx,
      timestampMs: idx * 50,
      featureVector176,
      presenceMask,
      leftHandDetected: false,
      rightHandDetected: true,
      poseDetected: false,
      faceDetected: false,
    };
  };

  let triggerCount = 0;
  for (let i = 0; i < 12; i++) {
    const res = tracker.pushFrame(makeStaticFrame(i), i * 50);
    if (res.completedSequence) triggerCount++;
  }
  assert.equal(triggerCount, 1);
  assert.equal(tracker.getStatus().state, 'COOLDOWN');
});

test('Everyday ISL gesture taxonomy covers all 18 everyday signs including SUPER with English and Kannada translations', () => {
  assert.equal(EVERYDAY_ISL_GESTURES.length, 18);
  const expectedLabels = [
    'HELLO_HI',
    'GOODBYE_BYE',
    'THANK_YOU',
    'EAT_EATING',
    'COME',
    'GO',
    'YES',
    'NO',
    'PLEASE',
    'SORRY',
    'HELP',
    'STOP',
    'WATER',
    'FOOD',
    'LOVE',
    'GOOD_MORNING',
    'HOW_ARE_YOU',
    'SUPER',
  ];
  const labelSet = new Set(EVERYDAY_ISL_GESTURES.map((g) => g.label));
  for (const label of expectedLabels) {
    assert.equal(labelSet.has(label), true, `Missing everyday label ${label}`);
  }
  for (const g of EVERYDAY_ISL_GESTURES) {
    assert.ok(g.englishTranslation.trim().length > 0);
    assert.ok(g.kannadaTranslation.trim().length > 0);
  }
});

test('normalizeMongoUri encodes unescaped @ in credentials and validateSafeMongoUri blocks loopback hosts', () => {
  assert.equal(
    normalizeMongoUri('mongodb+srv://demoUser:Pass@123@cluster0.example.mongodb.net/ishara_db'),
    'mongodb+srv://demoUser:Pass%40123@cluster0.example.mongodb.net/ishara_db'
  );
  assert.equal(
    normalizeMongoUri('mongodb+srv://demoUser:Pass%40123@cluster0.example.mongodb.net/'),
    'mongodb+srv://demoUser:Pass%40123@cluster0.example.mongodb.net/'
  );
  assert.equal(validateSafeMongoUri('mongodb+srv://u:p@127.0.0.1/db').valid, false);
  assert.equal(validateSafeMongoUri('https://example.com').valid, false);
  assert.equal(validateSafeMongoUri('mongodb+srv://u:p@1@mydb.example.mongodb.net/').valid, true);
});

test('summarizeHandPostureFromFrames identifies thumb-index ring with 3 extended fingers (SUPER gesture geometry)', () => {
  const hand: LandmarkPoint[] = Array.from({ length: 21 }, () => ({ x: 0.5, y: 0.5, z: 0 }));
  // Wrist[0], Middle MCP[9] sets scale
  hand[0] = { x: 0.5, y: 0.7, z: 0 };
  hand[3] = { x: 0.44, y: 0.58, z: 0 };
  hand[4] = { x: 0.46, y: 0.54, z: 0 }; // Thumb tip
  hand[6] = { x: 0.46, y: 0.56, z: 0 };
  hand[8] = { x: 0.465, y: 0.54, z: 0 }; // Index tip pinched close to thumb tip
  hand[9] = { x: 0.5, y: 0.58, z: 0 };
  hand[10] = { x: 0.5, y: 0.52, z: 0 };
  hand[12] = { x: 0.5, y: 0.42, z: 0 }; // Middle extended
  hand[14] = { x: 0.54, y: 0.53, z: 0 };
  hand[16] = { x: 0.54, y: 0.43, z: 0 }; // Ring extended
  hand[18] = { x: 0.58, y: 0.55, z: 0 };
  hand[20] = { x: 0.58, y: 0.46, z: 0 }; // Pinky extended

  const { featureVector176 } = extractFeatureVector176({
    leftHand: null,
    rightHand: hand,
    poseLandmarks: null,
    face: null,
  });

  const summary = summarizeHandPostureFromFrames([featureVector176]);
  assert.ok(summary.includes('Right:'), `Expected Right hand summary, got: ${summary}`);
  assert.ok(summary.includes('thumb-index ring + 3 fingers up'), `Expected ring summary, got: ${summary}`);
});

test('summarizeHandPostureFromFrames captures near-chin start to forward/downward wrist trajectory (THANK_YOU geometry)', () => {
  const buildPoseAndHandFrame = (wristY: number, wristZ: number) => {
    const pose: LandmarkPoint[] = Array.from({ length: 20 }, () => ({ x: 0.5, y: 0.5, z: 0 }));
    pose[0] = { x: 0.5, y: 0.35, z: -0.1 }; // Nose
    pose[11] = { x: 0.38, y: 0.55, z: 0 }; // L shoulder
    pose[12] = { x: 0.62, y: 0.55, z: 0 }; // R shoulder
    pose[16] = { x: 0.52, y: wristY, z: wristZ }; // R wrist
    return extractFeatureVector176({
      leftHand: null,
      rightHand: makeHand(0.52),
      poseLandmarks: pose,
      face: null,
    }).featureVector176;
  };

  const startVec = buildPoseAndHandFrame(0.38, -0.12); // Right hand near chin/face
  const endVec = buildPoseAndHandFrame(0.48, -0.28); // Moved forward (more negative Z) and down
  const trajSummary = summarizeHandPostureFromFrames([startVec, endVec]);
  assert.ok(trajSummary.includes('near-chin/face'), `Expected near-chin origin, got: ${trajSummary}`);
  assert.ok(trajSummary.includes('Trajectory:'), `Expected Trajectory summary, got: ${trajSummary}`);
});

test('GestureCompletionTracker retains pre-motion origin frames when a brief chin pause transitions into movement', () => {
  const tracker = new GestureCompletionTracker({
    holdFramesRequired: 8,
    minActiveFrames: 5,
    settleFramesRequired: 2,
    startEnergyThreshold: 0.01,
    settleEnergyThreshold: 0.008,
    cooldownMs: 800,
  });

  const makeFrame = (idx: number, dy: number): MultimodalFrame => {
    const right = makeHand(0.5).map((p, k) => (k > 4 ? { ...p, y: p.y + dy } : p));
    const { featureVector176, presenceMask } = extractFeatureVector176({
      leftHand: null,
      rightHand: right,
      poseLandmarks: null,
      face: null,
    });
    return {
      frameIndex: idx,
      timestampMs: idx * 40,
      featureVector176,
      presenceMask,
      leftHandDetected: false,
      rightHandDetected: true,
      poseDetected: false,
      faceDetected: false,
    };
  };

  // 3 steady pre-motion origin frames (chin pause)
  for (let i = 0; i < 3; i++) {
    const r = tracker.pushFrame(makeFrame(i, 0), i * 40);
    assert.equal(r.completedSequence, null);
  }
  // Dynamic forward motion frames + brief settle
  let completed: MultimodalFrame[] | null = null;
  for (let i = 3; i < 14; i++) {
    const dy = i < 9 ? (i - 2) * 0.035 : 0.21;
    const r = tracker.pushFrame(makeFrame(i, dy), i * 40);
    if (r.completedSequence) completed = r.completedSequence;
  }
  assert.ok(completed, 'Expected dynamic completion');
  assert.equal(completed![0].frameIndex, 0, 'Expected origin chin frame index 0 to be retained in completed sequence');
});

test('Signer-independent split prevents signer leakage across train, val, and test', () => {
  const makeSample = (id: string, signerCode: string): DatasetSampleRecord => ({
    sampleId: id,
    label: 'HELLO_NAMASTE',
    category: 'individual_signs',
    subcategory: 'Greetings',
    sampleType: 'dynamic',
    islGloss: 'NAMASTE',
    englishTranslation: 'Hello',
    kannadaTranslation: 'ನಮಸ್ಕಾರ',
    signerCode,
    source: 'webcam',
    fps: 24,
    durationMs: 1000,
    frameCount: 10,
    featureDim: 176,
    presenceSummary: { leftHandFrames: 10, rightHandFrames: 10, poseFrames: 10, faceFrames: 10 },
    contentHash: `hash-${id}`,
    frames: [],
    validated: true,
    createdAt: new Date().toISOString(),
  });

  const samples = [
    makeSample('S1', 'SIGNER_A'),
    makeSample('S2', 'SIGNER_A'),
    makeSample('S3', 'SIGNER_B'),
    makeSample('S4', 'SIGNER_C'),
    makeSample('S5', 'SIGNER_D'),
  ];

  const split = buildSignerIndependentSplit(samples);
  assert.equal(split.leakageDetected, false);
  assert.equal(split.train.length + split.val.length + split.test.length, 5);
});

test('Model manifest inspector reports MODEL_NOT_LOADED, MODEL_INCOMPATIBLE, and parses evaluation_report.json when ready', () => {
  const missing = evaluateDiskModelManifest('/tmp/non_existent_ishara_model_xyz');
  assert.equal(missing.status, 'MODEL_NOT_LOADED');

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'ishara-model-test-'));
  try {
    fs.writeFileSync(
      path.join(tmpDir, 'model_manifest.json'),
      JSON.stringify({ version: 'v1', inputDim: 63, labels: ['A'] })
    );
    const bad = evaluateDiskModelManifest(tmpDir);
    assert.equal(bad.status, 'MODEL_INCOMPATIBLE');

    fs.writeFileSync(
      path.join(tmpDir, 'model_manifest.json'),
      JSON.stringify({ version: 'v2-everyday', inputDim: 176, labels: ['HELLO_HI', 'THANK_YOU'] })
    );
    fs.writeFileSync(
      path.join(tmpDir, 'evaluation_report.json'),
      JSON.stringify({
        overallAccuracy: 0.91,
        perClass: {
          HELLO_HI: { accuracy: 0.95, support: 10, recognized: true },
          THANK_YOU: { accuracy: 0.87, support: 10, recognized: true },
        },
      })
    );
    const ready = evaluateDiskModelManifest(tmpDir);
    assert.equal(ready.status, 'MODEL_READY');
    assert.equal(ready.evaluation?.overallAccuracy, 0.91);
    assert.equal(ready.evaluation?.perClass?.HELLO_HI?.recognized, true);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('Security helpers reject NoSQL operators and verify scrypt + HMAC bearer tokens', () => {
  assert.equal(containsUnsafeMongoOperators({ label: { $gt: '' } }), true);
  assert.equal(containsUnsafeMongoOperators({ label: 'HELLO_NAMASTE' }), false);

  const { hash, salt } = hashPasswordScrypt('StrongPass123!');
  assert.equal(verifyPasswordScrypt('StrongPass123!', hash, salt), true);
  assert.equal(verifyPasswordScrypt('WrongPass', hash, salt), false);

  const issued = issueAdminToken();
  const verified = verifyAdminToken(issued.token);
  assert.ok(verified);
  assert.equal(verified?.role, 'dataset_admin');
});
