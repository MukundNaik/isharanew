import { GoogleGenAI } from '@google/genai';

let cachedClient: GoogleGenAI | null = null;

export function isGeminiVisionConfigured(): boolean {
  const key = process.env.GEMINI_API_KEY?.trim();
  return Boolean(key && key !== 'MY_GEMINI_API_KEY');
}

function getGeminiClient(): GoogleGenAI | null {
  if (!isGeminiVisionConfigured()) return null;
  if (!cachedClient) {
    cachedClient = new GoogleGenAI({
      apiKey: process.env.GEMINI_API_KEY!.trim(),
      httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
    });
  }
  return cachedClient;
}

export interface LandmarkSummaryInput {
  frameCount: number;
  leftHandFrames: number;
  rightHandFrames: number;
  poseFrames: number;
  faceFrames: number;
  browRaise?: boolean;
  headShake?: boolean;
  headNod?: boolean;
  handPostureSummary?: string;
}

function landmarkDist(vec: number[], offset: number, a: number, b: number): number {
  const ax = vec[offset + a * 3];
  const ay = vec[offset + a * 3 + 1];
  const az = vec[offset + a * 3 + 2];
  const bx = vec[offset + b * 3];
  const by = vec[offset + b * 3 + 1];
  const bz = vec[offset + b * 3 + 2];
  return Math.hypot(ax - bx, ay - by, az - bz);
}

function describeSingleHand(vec: number[], offset: number, handName: string): string {
  const palmScale = landmarkDist(vec, offset, 0, 9);
  if (palmScale < 0.05) {
    return `${handName}: uncalibrated`;
  }
  const thumbExt = landmarkDist(vec, offset, 0, 4) > landmarkDist(vec, offset, 0, 3) * 1.1;
  const indexExt = landmarkDist(vec, offset, 0, 8) > landmarkDist(vec, offset, 0, 6) * 1.12;
  const middleExt = landmarkDist(vec, offset, 0, 12) > landmarkDist(vec, offset, 0, 10) * 1.12;
  const ringExt = landmarkDist(vec, offset, 0, 16) > landmarkDist(vec, offset, 0, 14) * 1.12;
  const pinkyExt = landmarkDist(vec, offset, 0, 20) > landmarkDist(vec, offset, 0, 18) * 1.12;
  const thumbIndexGap = landmarkDist(vec, offset, 4, 8);
  const pinchedCircle = thumbIndexGap <= 0.48 && middleExt && ringExt && pinkyExt;

  const extended: string[] = [];
  if (thumbExt) extended.push('thumb');
  if (indexExt) extended.push('index');
  if (middleExt) extended.push('middle');
  if (ringExt) extended.push('ring');
  if (pinkyExt) extended.push('pinky');

  return `${handName}: extended=[${extended.join(',') || 'none'}], thumbIndexGap=${thumbIndexGap.toFixed(2)}${pinchedCircle ? ' (thumb-index ring + 3 fingers up)' : ''}`;
}

function summarizePoseTrajectory(startFrame: number[], endFrame: number[]): string | null {
  if (startFrame[174] !== 1 && endFrame[174] !== 1) return null;

  const s = startFrame[174] === 1 ? startFrame : endFrame;
  const e = endFrame[174] === 1 ? endFrame : startFrame;

  const noseDist = (frame: number[], wristIdx: number) =>
    Math.hypot(frame[wristIdx] - frame[126], frame[wristIdx + 1] - frame[127], frame[wristIdx + 2] - frame[128]);

  const cues: string[] = [];

  if (s[172] === 1 || e[172] === 1) {
    const startNose = noseDist(s, 141);
    const dx = e[141] - s[141];
    const dy = e[142] - s[142];
    const dz = e[143] - s[143];
    const nearChin = startNose <= 0.85 ? 'near-chin/face' : 'mid-torso';
    cues.push(`L-wrist started ${nearChin} (distNose=${startNose.toFixed(2)}, delta=[x:${dx.toFixed(2)},y:${dy.toFixed(2)},z:${dz.toFixed(2)}])`);
  }

  if (s[173] === 1 || e[173] === 1) {
    const startNose = noseDist(s, 144);
    const dx = e[144] - s[144];
    const dy = e[145] - s[145];
    const dz = e[146] - s[146];
    const nearChin = startNose <= 0.85 ? 'near-chin/face' : 'mid-torso';
    cues.push(`R-wrist started ${nearChin} (distNose=${startNose.toFixed(2)}, delta=[x:${dx.toFixed(2)},y:${dy.toFixed(2)},z:${dz.toFixed(2)}])`);
  }

  if ((e[172] === 1 && e[173] === 1) || (s[172] === 1 && s[173] === 1)) {
    const wristSep = Math.hypot(e[141] - e[144], e[142] - e[145], e[143] - e[146]);
    if (wristSep <= 0.55) {
      cues.push(`two-hand symmetrical contact/proximity (wristSep=${wristSep.toFixed(2)})`);
    }
  }

  return cues.length > 0 ? cues.join('; ') : null;
}

/**
 * Extracts factual geometric hand measurements and start-to-end 3D pose trajectory
 * from the 176-dim sequence so multimodal recognition sees exact spatial arcs alongside camera frames.
 */
export function summarizeHandPostureFromFrames(frames: number[][]): string {
  if (!Array.isArray(frames) || frames.length === 0) return 'No hand landmarks present.';

  const handFrames = frames.filter((f) => f && (f[172] === 1 || f[173] === 1));
  if (handFrames.length === 0) return 'No hand detected in landmarks.';

  const startFrame = handFrames[0];
  const endFrame = handFrames[handFrames.length - 1];

  const describeFrame = (f: number[]) => {
    const parts: string[] = [];
    if (f[172] === 1) parts.push(describeSingleHand(f, 0, 'Left'));
    if (f[173] === 1) parts.push(describeSingleHand(f, 63, 'Right'));
    return parts.join(' | ');
  };

  const endSummary = describeFrame(endFrame);
  const startSummary = describeFrame(startFrame);
  const traj = summarizePoseTrajectory(startFrame, endFrame);

  const segments: string[] = [];
  if (handFrames.length > 1 && startSummary !== endSummary) {
    segments.push(`Start[${startSummary}] -> End[${endSummary}]`);
  } else {
    segments.push(endSummary);
  }
  if (traj) {
    segments.push(`Trajectory: ${traj}`);
  }
  return segments.join(' || ');
}

export interface CandidateLabelInfo {
  label: string;
  englishTranslation: string;
  kannadaTranslation: string;
  islGloss: string;
}

export interface GeminiSignRecognitionOutput {
  recognized: boolean;
  label: string;
  englishWord: string;
  kannadaMeaning: string;
  confidence: number;
  visualObservation: string;
}

function parseBase64Snapshot(raw: string): { mime_type: string; data: string } | null {
  if (typeof raw !== 'string') return null;
  const trimmed = raw.trim();
  if (trimmed.length === 0 || trimmed.length > 600_000) return null;

  const match = trimmed.match(/^data:(image\/(?:jpeg|jpg|png|webp));base64,([A-Za-z0-9+/=]+)$/i);
  if (!match) return null;

  const mime = match[1].toLowerCase() === 'image/jpg' ? 'image/jpeg' : match[1].toLowerCase();
  return { mime_type: mime, data: match[2] };
}

export async function recognizeSignWithGemini(params: {
  snapshots: string[];
  landmarkSummary: LandmarkSummaryInput;
  candidateLabels: CandidateLabelInfo[];
  confidenceThreshold: number;
}): Promise<GeminiSignRecognitionOutput> {
  const ai = getGeminiClient();
  if (!ai) {
    throw new Error('GEMINI_API_KEY is not configured on the server.');
  }

  const parsedImages = params.snapshots
    .slice(0, 3)
    .map(parseBase64Snapshot)
    .filter((x): x is { mime_type: string; data: string } => x !== null);

  if (parsedImages.length === 0) {
    throw new Error('No valid visual JPEG/PNG snapshots were provided for sign recognition.');
  }

  const candidateListText = params.candidateLabels
    .map((c) => `${c.label}="${c.englishTranslation}"`)
    .join(', ');

  const lm = params.landmarkSummary;
  const promptText = `Identify the Indian Sign Language (ISL) or everyday hand sign visibly shown in these ${parsedImages.length} chronological camera image(s) (image 1 = start, last image = completion).

CRITICAL VISUAL GATE: First inspect the actual camera image pixels. If the images are black, blank, empty, or do NOT visibly show a human hand making a sign, you MUST immediately return recognized=false, label="UNKNOWN_SIGN", confidence=0.0 regardless of the tracking metadata below. Never infer a sign solely from numeric metadata when hands are not visibly present in the photos.

Supplementary tracking metadata (${lm.frameCount}f): L=${lm.leftHandFrames}, R=${lm.rightHandFrames}, pose=${lm.poseFrames}, browRaise=${Boolean(lm.browRaise)}, headShake=${Boolean(lm.headShake)}, headNod=${Boolean(lm.headNod)}
Hand & trajectory cues: ${lm.handPostureSummary || 'none'}

Labels: ${candidateListText}

Visual rules (when hands ARE clearly visible in the images):
- THANK_YOU (Thank you): Recognize any of these common gratitude gestures:
  (1) Flat/open hand starting near chin, lips, or mouth and moving forward/downward toward camera/listener (do NOT misclassify as STOP or HELLO_HI when the opening frame or trajectory shows hand near chin/face moving forward/down!).
  (2) Open hand touching chest/heart and extending straight forward outward.
  (3) Two open palms pressed together at chest/chin with a slight respectful forward bow/headNod (note: upright static two-palm wave without chin/bow is HELLO_HI; pressed gratitude/bow or chin-forward arc is THANK_YOU).
- SUPER (Super / Excellent): Thumb tip and index fingertip touching in a ring with middle, ring, and pinky extended upward (👌). Single-handed 👌 is ALWAYS SUPER, never ALPHA_F.
- STOP: Stationary raised open flat palm facing camera with no chin/chest origin or forward sweep.
- HELLO_HI: Open hand waving side-to-side laterally or casual raised greeting wave.
- GOODBYE_BYE: Open hand/fingers closing or waving farewell.
- YES: Thumbs up or head nod.
- NO: Shaking raised index finger, crossed hands, or head shake.
- HELP: Fist (thumb up) resting/lifting on flat open palm.
- LOVE: Arms crossed on chest or ILY handshape (thumb+index+pinky up).
- WATER: Cupped hand tilted toward mouth.
- EAT_EATING / FOOD: Fingers pinched toward mouth.
- COME / GO: Beckoning toward body vs pointing/sweeping away.
- PLEASE / SORRY: Open palm rubbing chest in a circle vs fist circling chest.
- GOOD_MORNING / HOW_ARE_YOU: Morning greeting vs palms rotating up with brow raise.
- Two-handed ISL letters (ALPHA_A..Z) or numbers (NUM_0..9) if clearly formed.

Output strict JSON.`;

  const inputBlocks = [
    ...parsedImages.map((img) => ({
      type: 'image' as const,
      mime_type: img.mime_type,
      data: img.data,
    })),
    {
      type: 'text' as const,
      text: promptText,
    },
  ];

  const schemaConfig = {
    type: 'text' as const,
    mime_type: 'application/json',
    schema: {
      type: 'object',
      properties: {
        recognized: {
          type: 'boolean',
          description: 'True if an intentional hand sign or gesture is visible.',
        },
        label: {
          type: 'string',
          description: 'Matched uppercase label ID (e.g. SUPER, THANK_YOU, STOP, HELLO_HI) or UNKNOWN_SIGN.',
        },
        englishWord: {
          type: 'string',
          description: 'Short clear English word or meaning.',
        },
        kannadaMeaning: {
          type: 'string',
          description: 'Kannada translation in Kannada script.',
        },
        confidence: {
          type: 'number',
          description: 'Confidence score from 0.0 to 1.0.',
        },
        visualObservation: {
          type: 'string',
          description: 'Short phrase describing observed hand shape.',
        },
      },
      required: [
        'recognized',
        'label',
        'englishWord',
        'kannadaMeaning',
        'confidence',
        'visualObservation',
      ],
    },
  };

  const sysInst =
    'You are an accurate, fast Indian Sign Language (ISL) and hand-gesture recognizer. Identify visible signs including SUPER (thumb-index ring with 3 fingers up 👌), everyday ISL signs, and two-handed ISL letters. Respond concisely and honestly.';

  let interaction;
  try {
    interaction = await ai.interactions.create({
      model: 'gemini-3.5-flash-lite',
      input: inputBlocks,
      system_instruction: sysInst,
      generation_config: {
        thinking_level: 'minimal',
      },
      response_format: schemaConfig,
      store: false,
    });
  } catch (primaryErr) {
    const msg = primaryErr instanceof Error ? primaryErr.message : String(primaryErr);
    if (msg.includes('503') || msg.includes('429') || msg.includes('UNAVAILABLE') || msg.includes('high demand')) {
      interaction = await ai.interactions.create({
        model: 'gemini-4-hydrogen',
        input: inputBlocks,
        system_instruction: sysInst,
        generation_config: {
          thinking_level: 'low',
        },
        response_format: schemaConfig,
        store: false,
      });
    } else {
      throw primaryErr;
    }
  }

  const rawText = interaction.output_text?.trim() || '{}';
  const parsed = JSON.parse(rawText) as Partial<GeminiSignRecognitionOutput>;

  const confidence =
    typeof parsed.confidence === 'number' && Number.isFinite(parsed.confidence)
      ? Math.max(0, Math.min(1, parsed.confidence))
      : 0;
  const label =
    typeof parsed.label === 'string' && parsed.label.trim()
      ? parsed.label.trim().toUpperCase().replace(/[^A-Z0-9_]/g, '_')
      : 'UNKNOWN_SIGN';
  const recognized =
    Boolean(parsed.recognized) && label !== 'UNKNOWN_SIGN' && confidence >= params.confidenceThreshold;

  return {
    recognized,
    label: recognized ? label : 'UNKNOWN_SIGN',
    englishWord:
      recognized && typeof parsed.englishWord === 'string' && parsed.englishWord.trim()
        ? parsed.englishWord.trim()
        : 'Unclear / Unrecognized Gesture',
    kannadaMeaning:
      recognized && typeof parsed.kannadaMeaning === 'string'
        ? parsed.kannadaMeaning.trim()
        : 'ಗುರುತಿಸಲಾಗದ ಚಿಹ್ನೆ',
    confidence,
    visualObservation:
      typeof parsed.visualObservation === 'string' ? parsed.visualObservation.trim() : '',
  };
}
