import React, { useState } from 'react';
import { AlertTriangle, ArrowRight, CheckCircle2, Layers, SlidersHorizontal } from 'lucide-react';
import { SpeechOutputBar } from '../components/SpeechOutputBar';
import { FEATURE_RANGES } from '../lib/featureSchema176';
import type { SystemStatusResponse } from '../types/ishara';

interface ContinuousTranslationPageProps {
  systemStatus: SystemStatusResponse | null;
  onNavigate: (tab: string) => void;
}

export const ContinuousTranslationPage: React.FC<ContinuousTranslationPageProps> = ({
  systemStatus,
  onNavigate,
}) => {
  const [windowSize, setWindowSize] = useState(48);
  const [stride, setStride] = useState(8);
  const [confidenceThreshold, setConfidenceThreshold] = useState(0.65);
  const [activeStage, setActiveStage] = useState<number>(1);

  const continuousStatus = systemStatus?.models.continuous.status || 'MODEL_NOT_LOADED';
  const modelOperational = continuousStatus === 'MODEL_READY';

  const stages = [
    {
      num: 1,
      name: 'Stage 1: Multimodal Landmark Extraction',
      status: 'OPERATIONAL',
      ready: true,
      summary:
        'Extracts 176-dimensional vectors per frame: Left Hand (63), Right Hand (63), Upper-Body Pose (24), Facial Expression & Head Pose (22), and Presence Masks (4) with sliding-window buffering.',
    },
    {
      num: 2,
      name: 'Stage 2: Sign Segmentation & Recognition',
      status: modelOperational ? 'OPERATIONAL' : continuousStatus,
      ready: modelOperational,
      summary:
        'Detects motion boundaries from hand displacement energy, suppresses uncertain predictions below threshold as UNKNOWN_SIGN, and decodes CTC/Transformer sequence outputs.',
    },
    {
      num: 3,
      name: 'Stage 3: ISL Grammar-Aware Sentence Construction',
      status: modelOperational ? 'OPERATIONAL' : 'AWAITING_TRAINED_MODEL',
      ready: modelOperational,
      summary:
        'Preserves ISL gloss ordering (Time-Topic-Comment / SOV) and integrates facial non-manual markers (eyebrow raise for questions, head shake for clause-final negation) without forcing English syntax.',
    },
    {
      num: 4,
      name: 'Stage 4: Bilingual Language Translation',
      status: modelOperational ? 'OPERATIONAL' : 'AWAITING_TRAINED_MODEL',
      ready: modelOperational,
      summary:
        'Translates complete ISL clause meaning into natural English and Kannada sentences rather than naive word-by-word gloss substitution.',
    },
    {
      num: 5,
      name: 'Stage 5: Bilingual Speech Synthesis',
      status: 'OPERATIONAL',
      ready: true,
      summary:
        'Outputs spoken Indian English (en-IN) and Kannada (kn-IN) with play, pause, repeat, and adjustable speech rate.',
    },
  ];

  const selectedStage = stages.find((s) => s.num === activeStage) || stages[0];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold text-white">Continuous ISL Translation Engine</h1>
          <p className="text-xs text-slate-400 mt-0.5">
            Five-stage multimodal continuous Indian Sign Language recognition and bilingual translation pipeline.
          </p>
        </div>

        <button
          type="button"
          onClick={() => onNavigate('live')}
          className="inline-flex items-center gap-2 rounded-lg bg-gradient-to-r from-indigo-600 to-violet-600 px-4 py-2 text-xs font-semibold text-white hover:from-indigo-500 hover:to-violet-500 transition-all whitespace-nowrap"
        >
          Open Live Capture Stage
          <ArrowRight className="h-4 w-4" />
        </button>
      </div>

      {!modelOperational && (
        <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-xs text-amber-200 flex items-start gap-2.5">
          <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400 mt-0.5" />
          <div>
            <span className="font-semibold">End-to-End Inference Status: {continuousStatus}.</span> Stages 1 (176-dim
            multimodal extraction), Stage 2 motion-boundary segmentation, and Stage 5 (en-IN/kn-IN speech engine) are
            operational. End-to-end sign-to-sentence translation awaits a trained and evaluated ISL sequence model.
          </div>
        </div>
      )}

      {/* Interactive 5-Stage Pipeline Selector */}
      <div className="grid grid-cols-1 md:grid-cols-5 gap-3">
        {stages.map((st) => {
          const active = activeStage === st.num;
          return (
            <button
              key={st.num}
              type="button"
              onClick={() => setActiveStage(st.num)}
              className={`text-left rounded-xl border p-4 transition-all ${
                active
                  ? 'border-indigo-500 bg-indigo-600/15'
                  : 'border-slate-800 bg-[#0D1424] hover:border-slate-700'
              }`}
            >
              <div className="flex items-center justify-between gap-2 mb-2">
                <span className="font-mono text-xs text-indigo-400">0{st.num}</span>
                {st.ready ? (
                  <CheckCircle2 className="h-4 w-4 text-emerald-400 shrink-0" />
                ) : (
                  <AlertTriangle className="h-4 w-4 text-amber-400 shrink-0" />
                )}
              </div>
              <div className="text-xs font-semibold text-white leading-snug">
                {st.name.replace(/^Stage \d:\s*/, '')}
              </div>
              <div className={`mt-2 font-mono text-[11px] ${st.ready ? 'text-emerald-400' : 'text-amber-300'}`}>
                {st.status}
              </div>
            </button>
          );
        })}
      </div>

      {/* Selected Stage Deep Specification + Sliding Window Parameters */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        <div className="xl:col-span-2 rounded-xl border border-slate-800 bg-[#0D1424] p-6 space-y-5">
          <div className="flex items-center gap-2.5">
            <Layers className="h-5 w-5 text-indigo-400" />
            <h2 className="text-base font-semibold text-white">{selectedStage.name}</h2>
          </div>
          <p className="text-sm text-slate-300 leading-relaxed">{selectedStage.summary}</p>

          {/* Verified 176-Dimensional Feature Layout Table */}
          <div className="space-y-2">
            <h3 className="text-xs font-semibold text-slate-200">
              Verified 176-Dimensional Multimodal Feature Tensor Layout
            </h3>
            <div className="overflow-x-auto rounded-lg border border-slate-800">
              <table className="w-full text-left text-xs">
                <thead className="bg-[#070B14] text-slate-400 border-b border-slate-800">
                  <tr>
                    <th className="px-3.5 py-2.5 font-medium">Modality Slice</th>
                    <th className="px-3.5 py-2.5 font-medium">Index Range</th>
                    <th className="px-3.5 py-2.5 font-medium text-right">Dimensions</th>
                    <th className="px-3.5 py-2.5 font-medium">Normalization</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70 font-mono text-[11px]">
                  <tr>
                    <td className="px-3.5 py-2 text-sky-400">Left Hand (21 pts)</td>
                    <td className="px-3.5 py-2 text-slate-300">
                      [{FEATURE_RANGES.leftHand.start} .. {FEATURE_RANGES.leftHand.start + FEATURE_RANGES.leftHand.length - 1}]
                    </td>
                    <td className="px-3.5 py-2 text-right text-white tabular-nums">{FEATURE_RANGES.leftHand.length}</td>
                    <td className="px-3.5 py-2 font-sans text-slate-400">Wrist-origin &amp; palm-scale</td>
                  </tr>
                  <tr>
                    <td className="px-3.5 py-2 text-violet-400">Right Hand (21 pts)</td>
                    <td className="px-3.5 py-2 text-slate-300">
                      [{FEATURE_RANGES.rightHand.start} .. {FEATURE_RANGES.rightHand.start + FEATURE_RANGES.rightHand.length - 1}]
                    </td>
                    <td className="px-3.5 py-2 text-right text-white tabular-nums">{FEATURE_RANGES.rightHand.length}</td>
                    <td className="px-3.5 py-2 font-sans text-slate-400">Wrist-origin &amp; palm-scale</td>
                  </tr>
                  <tr>
                    <td className="px-3.5 py-2 text-indigo-400">Upper-Body Pose (8 pts)</td>
                    <td className="px-3.5 py-2 text-slate-300">
                      [{FEATURE_RANGES.upperPose.start} .. {FEATURE_RANGES.upperPose.start + FEATURE_RANGES.upperPose.length - 1}]
                    </td>
                    <td className="px-3.5 py-2 text-right text-white tabular-nums">{FEATURE_RANGES.upperPose.length}</td>
                    <td className="px-3.5 py-2 font-sans text-slate-400">Shoulder midpoint &amp; width</td>
                  </tr>
                  <tr>
                    <td className="px-3.5 py-2 text-amber-300">Facial Cues &amp; Head Pose</td>
                    <td className="px-3.5 py-2 text-slate-300">
                      [{FEATURE_RANGES.facialFeatures.start} .. {FEATURE_RANGES.facialFeatures.start + FEATURE_RANGES.facialFeatures.length - 1}]
                    </td>
                    <td className="px-3.5 py-2 text-right text-white tabular-nums">{FEATURE_RANGES.facialFeatures.length}</td>
                    <td className="px-3.5 py-2 font-sans text-slate-400">14 blendshapes + 3 angles + 5 ratios</td>
                  </tr>
                  <tr>
                    <td className="px-3.5 py-2 text-emerald-400">Presence Masks</td>
                    <td className="px-3.5 py-2 text-slate-300">
                      [{FEATURE_RANGES.presenceMasks.start} .. {FEATURE_RANGES.presenceMasks.start + FEATURE_RANGES.presenceMasks.length - 1}]
                    </td>
                    <td className="px-3.5 py-2 text-right text-white tabular-nums">{FEATURE_RANGES.presenceMasks.length}</td>
                    <td className="px-3.5 py-2 font-sans text-slate-400">Binary [L, R, Pose, Face]</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        </div>

        {/* Sliding-Window & Grammar Parameters */}
        <div className="rounded-xl border border-slate-800 bg-[#0D1424] p-5 space-y-5">
          <div className="flex items-center gap-2">
            <SlidersHorizontal className="h-4 w-4 text-indigo-400" />
            <h2 className="text-sm font-semibold text-white">Pipeline Parameters</h2>
          </div>

          <div className="space-y-4 text-xs">
            <div>
              <div className="flex justify-between text-slate-300 mb-1">
                <span>Sliding Window Buffer</span>
                <span className="font-mono tabular-nums">{windowSize} frames</span>
              </div>
              <input
                type="range"
                min="16"
                max="120"
                step="4"
                value={windowSize}
                onChange={(e) => setWindowSize(Number(e.target.value))}
                className="w-full accent-indigo-500"
              />
            </div>

            <div>
              <div className="flex justify-between text-slate-300 mb-1">
                <span>Window Stride</span>
                <span className="font-mono tabular-nums">{stride} frames</span>
              </div>
              <input
                type="range"
                min="2"
                max="24"
                step="2"
                value={stride}
                onChange={(e) => setStride(Number(e.target.value))}
                className="w-full accent-indigo-500"
              />
            </div>

            <div>
              <div className="flex justify-between text-slate-300 mb-1">
                <span>Unknown-Sign Rejection Threshold</span>
                <span className="font-mono tabular-nums">{confidenceThreshold.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min="0.40"
                max="0.95"
                step="0.05"
                value={confidenceThreshold}
                onChange={(e) => setConfidenceThreshold(Number(e.target.value))}
                className="w-full accent-indigo-500"
              />
            </div>
          </div>

          <div className="rounded-lg border border-slate-800 bg-[#070B14] p-3.5 space-y-2 text-xs">
            <div className="font-semibold text-slate-200">ISL Grammar Rules Preserved</div>
            <ul className="space-y-1.5 text-slate-400 list-disc pl-4">
              <li>Time-Topic-Comment &amp; SOV clause ordering</li>
              <li>Clause-final negation with simultaneous head-shake cue</li>
              <li>WH-questions placed clause-finally with brow-raise marker</li>
            </ul>
          </div>
        </div>
      </div>

      <SpeechOutputBar englishText="" kannadaText="" />
    </div>
  );
};
