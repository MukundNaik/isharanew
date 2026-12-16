import React, { useState } from 'react';
import { AlertTriangle, CheckCircle2, Layers } from 'lucide-react';
import type { SystemStatusResponse } from '../types/ishara';

interface AboutPageProps {
  systemStatus: SystemStatusResponse | null;
}

export const AboutPage: React.FC<AboutPageProps> = ({ systemStatus }) => {
  const modelReady = systemStatus?.models.continuous.status === 'MODEL_READY';
  const dbReady = Boolean(systemStatus?.mongodb.connected);

  const nodes = [
    {
      id: 'input',
      title: '1. Multimodal Input',
      status: 'OPERATIONAL',
      operational: true,
      detail: 'Browser WebRTC Webcam & Recorded Video Uploader (validated up to MAX_VIDEO_MB with batched seeking).',
    },
    {
      id: 'stage1',
      title: '2. Stage 1: 176-dim Extraction',
      status: 'OPERATIONAL',
      operational: true,
      detail:
        'MediaPipe HandLandmarker (2x21 landmarks, Left/Right ordered), PoseLandmarker (upper body), FaceLandmarker (blendshapes + head pose), and presence masks.',
    },
    {
      id: 'stage2',
      title: '3. Stage 2: Sign Recognition',
      status: modelReady ? 'OPERATIONAL' : 'AWAITING_TRAINED_MODEL',
      operational: modelReady,
      detail:
        'Motion-energy boundary segmentation is operational; TensorFlow/Keras BiLSTM+GRU+CTC / Conformer inference activates once real ISL weights are loaded.',
    },
    {
      id: 'stage3',
      title: '4. Stage 3: ISL Grammar',
      status: modelReady ? 'OPERATIONAL' : 'UNDER_DEVELOPMENT',
      operational: modelReady,
      detail:
        'Preserves ISL Time-Topic-Comment & SOV clause ordering and incorporates non-manual cues (eyebrow raise, head-shake negation).',
    },
    {
      id: 'stage4',
      title: '5. Stage 4: EN & KN Translation',
      status: modelReady ? 'OPERATIONAL' : 'UNDER_DEVELOPMENT',
      operational: modelReady,
      detail:
        'Meaning-preserving multimodal sequence-to-sequence translation into English and Kannada without word-by-word gloss calques.',
    },
    {
      id: 'stage5',
      title: '6. Stage 5: Bilingual Speech',
      status: 'OPERATIONAL',
      operational: true,
      detail: 'Web Speech API synthesis supporting en-IN (Indian English) and kn-IN (Kannada) with speed, pause, and repeat.',
    },
    {
      id: 'mongo',
      title: '7. MongoDB Atlas (ishara_db)',
      status: dbReady ? 'CONNECTED' : 'CONFIG_REQUIRED',
      operational: dbReady,
      detail:
        'Stores recognition_history, video_uploads, app_sessions, dataset_samples, dataset_labels, model_versions, and learning_progress.',
    },
  ];

  const [selectedNode, setSelectedNode] = useState(nodes[0]);

  return (
    <div className="space-y-8 max-w-5xl">
      <div>
        <h1 className="text-2xl font-bold text-white">About ISHARA</h1>
        <p className="text-sm text-slate-300 mt-1">
          Breaking Communication Barriers Through AI — Indian Sign Language Recognition and Continuous Translation System.
        </p>
      </div>

      {/* Problem & Proposed System */}
      <section className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="rounded-xl border border-slate-800 bg-[#0D1424] p-5 space-y-2.5">
          <h2 className="text-sm font-semibold text-white">Existing Communication Challenges</h2>
          <p className="text-xs text-slate-300 leading-relaxed">
            Millions of Deaf and hard-of-hearing individuals in India use Indian Sign Language (ISL), yet most public
            services, clinics, classrooms, and workplaces lack ISL fluency. Existing academic demos frequently ignore
            the second hand, restrict recognition to static alphabets, ignore non-manual facial grammar, or assume
            English word order.
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#0D1424] p-5 space-y-2.5">
          <h2 className="text-sm font-semibold text-white">Proposed ISHARA System</h2>
          <p className="text-xs text-slate-300 leading-relaxed">
            ISHARA provides an honest, full-stack engineering platform: real-time two-hand + pose + facial 176-dim
            landmark capture, multi-signer dataset collection across signs, phrases, and continuous sentences, a
            five-stage translation pipeline, signer-independent evaluation, and bilingual English &amp; Kannada speech
            output.
          </p>
        </div>
      </section>

      {/* Interactive Architecture Diagram */}
      <section className="rounded-xl border border-slate-800 bg-[#0D1424] p-6 space-y-5">
        <div className="flex items-center gap-2">
          <Layers className="h-5 w-5 text-indigo-400" />
          <div>
            <h2 className="text-base font-semibold text-white">Interactive System Architecture</h2>
            <p className="text-xs text-slate-400">
              Select any node below to inspect operational status vs. components awaiting trained ISL weights.
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
          {nodes.map((node) => {
            const active = selectedNode.id === node.id;
            return (
              <button
                key={node.id}
                type="button"
                onClick={() => setSelectedNode(node)}
                className={`text-left rounded-lg border p-3.5 transition-all ${
                  active
                    ? 'border-indigo-500 bg-indigo-600/15'
                    : 'border-slate-800 bg-[#070B14] hover:border-slate-700'
                }`}
              >
                <div className="flex items-center justify-between gap-2 mb-1.5">
                  {node.operational ? (
                    <CheckCircle2 className="h-4 w-4 text-emerald-400 shrink-0" />
                  ) : (
                    <AlertTriangle className="h-4 w-4 text-amber-400 shrink-0" />
                  )}
                  <span className={`font-mono text-[10px] ${node.operational ? 'text-emerald-400' : 'text-amber-300'}`}>
                    {node.status}
                  </span>
                </div>
                <div className="text-xs font-semibold text-white">{node.title}</div>
              </button>
            );
          })}
        </div>

        <div className="rounded-lg border border-slate-800 bg-[#070B14] p-4 space-y-1.5">
          <div className="flex items-center justify-between">
            <span className="text-sm font-semibold text-white">{selectedNode.title}</span>
            <span className={`font-mono text-xs ${selectedNode.operational ? 'text-emerald-400' : 'text-amber-300'}`}>
              {selectedNode.status}
            </span>
          </div>
          <p className="text-xs text-slate-300 leading-relaxed">{selectedNode.detail}</p>
        </div>
      </section>

      {/* Honest Readiness Matrix & Technologies */}
      <section className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="rounded-xl border border-slate-800 bg-[#0D1424] p-5 space-y-3">
          <h2 className="text-sm font-semibold text-white">Current Development Readiness</h2>
          <ul className="space-y-2 text-xs text-slate-300">
            <li className="flex items-start gap-2">
              <CheckCircle2 className="h-4 w-4 text-emerald-400 shrink-0 mt-0.5" />
              <span>
                <strong>Operational Now:</strong> Dual-hand (2×21), upper-body pose, and facial landmark capture
                (176-dim), recorded video batch extraction, full 4-category dataset capture, MongoDB Atlas APIs,
                signer-independent split checker, Learn ISL curriculum, and en-IN / kn-IN speech output.
              </span>
            </li>
            <li className="flex items-start gap-2">
              <AlertTriangle className="h-4 w-4 text-amber-400 shrink-0 mt-0.5" />
              <span>
                <strong>Awaiting Real ISL Training Data &amp; Weights:</strong> Trained BiLSTM+GRU+CTC, Temporal
                Transformer, Conformer, and Seq2Seq translation checkpoints evaluated via WER, SER, and confusion
                matrices on multi-signer test splits.
              </span>
            </li>
          </ul>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#0D1424] p-5 space-y-3">
          <h2 className="text-sm font-semibold text-white">Technology Stack &amp; Future Scope</h2>
          <ul className="space-y-1.5 text-xs text-slate-300 list-disc pl-4">
            <li>Frontend: React 19, TypeScript, Tailwind CSS, MediaPipe Tasks Vision (WASM/WebGL), Web Speech API.</li>
            <li>Backend: Node.js + Express REST APIs, Python FastAPI + TensorFlow/Keras ML inference service.</li>
            <li>Database: MongoDB Atlas (<code className="font-mono text-indigo-300">ishara_db</code>) with indexed collections.</li>
            <li>Future Scope: Regional ISL dialect expansion across Karnataka, multi-signer continuous corpus growth, and offline edge quantization.</li>
          </ul>
        </div>
      </section>
    </div>
  );
};
