import React, { useCallback, useEffect, useRef, useState } from 'react';
import { BookOpen, Camera, CameraOff, CheckCircle2, GraduationCap } from 'lucide-react';
import { SpeechOutputBar } from '../components/SpeechOutputBar';
import { apiFetch } from '../lib/apiClient';
import { drawMultimodalOverlay, mediapipeEngine } from '../lib/mediapipeEngine';
import type { CurriculumLesson, DatasetCategoryKey } from '../types/ishara';

interface ProgressEntry {
  completed: boolean;
  practiceCount: number;
  lastPracticedAt: string;
}

export const LearnIslPage: React.FC = () => {
  const [lessons, setLessons] = useState<CurriculumLesson[]>([]);
  const [progress, setProgress] = useState<Record<string, ProgressEntry>>({});
  const [filterCat, setFilterCat] = useState<DatasetCategoryKey | 'all'>('all');
  const [selectedLesson, setSelectedLesson] = useState<CurriculumLesson | null>(null);

  // Practice mirror camera
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);
  const [practiceCamActive, setPracticeCamActive] = useState(false);
  const [handsStatus, setHandsStatus] = useState({ left: false, right: false });

  const loadCurriculum = useCallback(async () => {
    try {
      const res = await apiFetch<{
        lessons: CurriculumLesson[];
        progress: Record<string, ProgressEntry>;
      }>('/api/learning/lessons');
      setLessons(res.lessons);
      setProgress(res.progress || {});
      if (res.lessons.length > 0 && !selectedLesson) {
        setSelectedLesson(res.lessons[0]);
      }
    } catch {
      // ignore
    }
  }, [selectedLesson]);

  useEffect(() => {
    loadCurriculum();
    return () => {
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
      if (streamRef.current) streamRef.current.getTracks().forEach((t) => t.stop());
    };
  }, [loadCurriculum]);

  const stopPracticeCam = () => {
    if (rafRef.current) cancelAnimationFrame(rafRef.current);
    rafRef.current = null;
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    setPracticeCamActive(false);
  };

  const startPracticeCam = async () => {
    stopPracticeCam();
    try {
      const init = await mediapipeEngine.initialize();
      if (!init.ready) return;
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 360 }, facingMode: 'user' },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setPracticeCamActive(true);
      let idx = 0;
      const loop = () => {
        const v = videoRef.current;
        const c = canvasRef.current;
        if (!v || !c || !streamRef.current) return;
        if (v.readyState >= 2) {
          if (c.width !== v.videoWidth || c.height !== v.videoHeight) {
            c.width = v.videoWidth || 640;
            c.height = v.videoHeight || 360;
          }
          const det = mediapipeEngine.detectFrame(v, performance.now(), idx++);
          drawMultimodalOverlay(c, det, { mirrored: true });
          setHandsStatus({
            left: det.frame.leftHandDetected,
            right: det.frame.rightHandDetected,
          });
        }
        rafRef.current = requestAnimationFrame(loop);
      };
      rafRef.current = requestAnimationFrame(loop);
    } catch {
      stopPracticeCam();
    }
  };

  const handleMarkPracticed = async (lessonId: string) => {
    try {
      await apiFetch('/api/learning/progress', {
        method: 'POST',
        body: JSON.stringify({ lessonId, completed: true }),
      });
      setProgress((prev) => ({
        ...prev,
        [lessonId]: {
          completed: true,
          practiceCount: (prev[lessonId]?.practiceCount || 0) + 1,
          lastPracticedAt: new Date().toISOString(),
        },
      }));
    } catch {
      // fallback local progress
    }
  };

  const visibleLessons =
    filterCat === 'all' ? lessons : lessons.filter((l) => l.category === filterCat);
  const completedCount = Object.values(progress).filter((p) => p.completed).length;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold text-white">Learn Indian Sign Language (ISL)</h1>
          <p className="text-xs text-slate-400 mt-0.5">
            Verified ISLRTC-aligned instructional guides with interactive dual-hand practice mirror and bilingual audio.
          </p>
        </div>

        <div className="text-xs font-mono text-slate-300 rounded-lg border border-slate-800 bg-[#0D1424] px-3.5 py-2 tabular-nums">
          Progress: {completedCount} / {lessons.length} lessons completed
        </div>
      </div>

      {/* Explicit separation from AI predictions */}
      <div className="rounded-xl border border-sky-500/25 bg-sky-500/10 px-4 py-3 text-xs text-sky-200 flex items-center gap-2.5">
        <BookOpen className="h-4 w-4 shrink-0 text-sky-400" />
        <span>
          <strong>Verified Educational Curriculum:</strong> These lessons use curated ISL instructional standards and are
          distinct from automated AI model recognition predictions.
        </span>
      </div>

      {/* Filter Tabs */}
      <div className="flex flex-wrap items-center gap-1.5 rounded-xl border border-slate-800 bg-[#0D1424] p-1.5 text-xs">
        {[
          { key: 'all', label: 'All Lessons' },
          { key: 'alphabets_numbers', label: 'Alphabets & Numbers' },
          { key: 'individual_signs', label: 'Individual Signs' },
          { key: 'phrases', label: 'Daily Phrases' },
          { key: 'sentences_conversations', label: 'Sentence Examples' },
        ].map((tab) => (
          <button
            key={tab.key}
            type="button"
            onClick={() => setFilterCat(tab.key as DatasetCategoryKey | 'all')}
            className={`px-3 py-1.5 rounded-lg font-medium transition-colors whitespace-nowrap ${
              filterCat === tab.key ? 'bg-indigo-600 text-white' : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            {tab.label}
          </button>
        ))}
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        {/* Lesson List */}
        <div className="rounded-xl border border-slate-800 bg-[#0D1424] divide-y divide-slate-800/70 max-h-[620px] overflow-y-auto">
          {visibleLessons.map((lesson) => {
            const done = progress[lesson.id]?.completed;
            const active = selectedLesson?.id === lesson.id;
            return (
              <button
                key={lesson.id}
                type="button"
                onClick={() => setSelectedLesson(lesson)}
                className={`w-full text-left p-4 transition-colors ${
                  active ? 'bg-indigo-600/20' : 'hover:bg-slate-800/40'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-white">{lesson.title}</span>
                  {done && <CheckCircle2 className="h-4 w-4 text-emerald-400 shrink-0" />}
                </div>
                <div className="text-xs text-slate-400 mt-1">
                  {lesson.subcategory} · <span className="font-mono text-indigo-300">{lesson.islGloss}</span>
                </div>
              </button>
            );
          })}
        </div>

        {/* Selected Lesson + Interactive Practice Stage */}
        {selectedLesson && (
          <div className="xl:col-span-2 space-y-4">
            <div className="rounded-xl border border-slate-800 bg-[#0D1424] p-6 space-y-5">
              <div className="flex flex-wrap items-start justify-between gap-4">
                <div>
                  <div className="text-xs text-indigo-400">
                    {selectedLesson.subcategory} · {selectedLesson.bothHandsRequired ? 'Two-Handed Sign' : 'Single/Dominant Hand'}
                  </div>
                  <h2 className="text-lg font-bold text-white mt-1">{selectedLesson.title}</h2>
                  <div className="mt-1 text-xs font-mono text-slate-300">
                    ISL Gloss: {selectedLesson.islGloss}
                  </div>
                </div>

                <button
                  type="button"
                  onClick={() => handleMarkPracticed(selectedLesson.id)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-emerald-500 transition-colors whitespace-nowrap"
                >
                  <GraduationCap className="h-4 w-4" />
                  {progress[selectedLesson.id]?.completed ? 'Practiced (Log Again)' : 'Mark as Practiced'}
                </button>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
                <div className="rounded-lg border border-slate-800 bg-[#070B14] p-4 space-y-1.5">
                  <div className="font-semibold text-slate-200">Hand Configuration</div>
                  <p className="text-slate-300 leading-relaxed">{selectedLesson.handConfiguration}</p>
                </div>
                <div className="rounded-lg border border-slate-800 bg-[#070B14] p-4 space-y-1.5">
                  <div className="font-semibold text-slate-200">Non-Manual Grammatical Cues</div>
                  <p className="text-slate-300 leading-relaxed">{selectedLesson.nonManualCues}</p>
                </div>
              </div>

              <div className="space-y-2">
                <div className="text-xs font-semibold text-slate-200">Step-by-Step Execution Guide</div>
                <ol className="space-y-1.5 text-xs text-slate-300 list-decimal pl-5">
                  {selectedLesson.steps.map((step, i) => (
                    <li key={i}>{step}</li>
                  ))}
                </ol>
              </div>

              {/* Live Practice Mirror */}
              <div className="rounded-lg border border-slate-800 bg-[#070B14] p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <div className="text-xs font-semibold text-white">Practice Landmark Mirror</div>
                    <div className="text-[11px] text-slate-400">
                      Verify your Left &amp; Right hand visibility in MediaPipe while practicing this sign.
                    </div>
                  </div>
                  {!practiceCamActive ? (
                    <button
                      type="button"
                      onClick={startPracticeCam}
                      className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500"
                    >
                      <Camera className="h-3.5 w-3.5" />
                      Start Practice Mirror
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={stopPracticeCam}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-red-500/40 bg-red-500/15 px-3 py-1.5 text-xs text-red-200"
                    >
                      <CameraOff className="h-3.5 w-3.5" />
                      Stop Mirror
                    </button>
                  )}
                </div>

                {practiceCamActive && (
                  <div className="space-y-2">
                    <div className="relative aspect-video max-h-64 rounded-lg overflow-hidden bg-black">
                      <video
                        ref={videoRef}
                        muted
                        playsInline
                        className="h-full w-full object-contain -scale-x-100"
                      />
                      <canvas
                        ref={canvasRef}
                        className="pointer-events-none absolute inset-0 h-full w-full object-contain"
                      />
                    </div>
                    <div className="flex items-center gap-4 text-xs font-mono">
                      <span className={handsStatus.left ? 'text-sky-400' : 'text-slate-500'}>
                        Left Hand: {handsStatus.left ? 'VISIBLE' : 'NOT DETECTED'}
                      </span>
                      <span className={handsStatus.right ? 'text-violet-400' : 'text-slate-500'}>
                        Right Hand: {handsStatus.right ? 'VISIBLE' : 'NOT DETECTED'}
                      </span>
                    </div>
                  </div>
                )}
              </div>

              <div className="text-[11px] text-slate-500">
                Reference Source: {selectedLesson.verifiedSource}
              </div>
            </div>

            <SpeechOutputBar
              englishText={selectedLesson.englishText}
              kannadaText={selectedLesson.kannadaText}
              title="Lesson Pronunciation (en-IN / kn-IN)"
            />
          </div>
        )}
      </div>
    </div>
  );
};
