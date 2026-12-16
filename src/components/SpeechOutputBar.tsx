import React, { useEffect, useState } from 'react';
import { Pause, Play, RotateCcw, Square, Volume2 } from 'lucide-react';
import { speechEngine, type VoiceDiagnostics } from '../lib/speechEngine';

interface SpeechOutputBarProps {
  englishText: string;
  kannadaText: string;
  title?: string;
}

export const SpeechOutputBar: React.FC<SpeechOutputBarProps> = ({
  englishText,
  kannadaText,
  title = 'Stage 5: Bilingual Speech Output (en-IN / kn-IN)',
}) => {
  const [selectedLang, setSelectedLang] = useState<'en-IN' | 'kn-IN'>('en-IN');
  const [rate, setRate] = useState(1.0);
  const [speaking, setSpeaking] = useState(false);
  const [paused, setPaused] = useState(false);
  const [speechError, setSpeechError] = useState<string | null>(null);
  const [voices, setVoices] = useState<VoiceDiagnostics>(() => speechEngine.getDiagnostics());

  useEffect(() => {
    const refresh = () => setVoices(speechEngine.getDiagnostics());
    refresh();
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.onvoiceschanged = refresh;
    }
    return () => {
      if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
        window.speechSynthesis.onvoiceschanged = null;
      }
    };
  }, []);

  const activeText = selectedLang === 'en-IN' ? englishText : kannadaText;

  const handlePlay = () => {
    setSpeechError(null);
    if (paused) {
      speechEngine.resume();
      setPaused(false);
      setSpeaking(true);
      return;
    }
    const ok = speechEngine.speak(activeText, selectedLang, {
      rate,
      onStart: () => {
        setSpeaking(true);
        setPaused(false);
      },
      onEnd: () => {
        setSpeaking(false);
        setPaused(false);
      },
      onError: (err) => {
        setSpeaking(false);
        setPaused(false);
        setSpeechError(err);
      },
    });
    if (!ok && !speechError) {
      setSpeaking(false);
    }
  };

  const handlePause = () => {
    speechEngine.pause();
    setPaused(true);
  };

  const handleStop = () => {
    speechEngine.stop();
    setSpeaking(false);
    setPaused(false);
  };

  const handleRepeat = () => {
    setSpeechError(null);
    speechEngine.speak(activeText, selectedLang, {
      rate,
      onStart: () => {
        setSpeaking(true);
        setPaused(false);
      },
      onEnd: () => {
        setSpeaking(false);
        setPaused(false);
      },
      onError: (err) => {
        setSpeaking(false);
        setSpeechError(err);
      },
    });
  };

  return (
    <div className="rounded-xl border border-slate-800 bg-[#0D1424] p-4 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <Volume2 className="h-4 w-4 text-indigo-400" />
          <span className="text-xs font-semibold text-slate-200">{title}</span>
        </div>

        <div className="flex items-center gap-1 rounded-lg bg-[#070B14] p-1 border border-slate-800">
          <button
            type="button"
            onClick={() => setSelectedLang('en-IN')}
            className={`px-3 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
              selectedLang === 'en-IN'
                ? 'bg-indigo-600 text-white'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            English (en-IN)
          </button>
          <button
            type="button"
            onClick={() => setSelectedLang('kn-IN')}
            className={`px-3 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
              selectedLang === 'kn-IN'
                ? 'bg-violet-600 text-white'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            Kannada (kn-IN)
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
        <div className="rounded-lg border border-slate-800/80 bg-[#070B14] p-3">
          <div className="text-xs text-slate-400 mb-1">English Output</div>
          <p className="text-sm text-slate-100 min-h-[1.5rem]">
            {englishText || <span className="text-slate-500">No translated English text available yet.</span>}
          </p>
        </div>
        <div className="rounded-lg border border-slate-800/80 bg-[#070B14] p-3">
          <div className="text-xs text-slate-400 mb-1">Kannada Output (ಕನ್ನಡ)</div>
          <p className="text-sm text-slate-100 min-h-[1.5rem]">
            {kannadaText || <span className="text-slate-500">No translated Kannada text available yet.</span>}
          </p>
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={handlePlay}
            disabled={!activeText.trim() || !voices.supported}
            className="inline-flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-indigo-600 to-blue-600 px-3.5 py-2 text-xs font-semibold text-white hover:from-indigo-500 hover:to-blue-500 disabled:opacity-40 transition-all whitespace-nowrap"
          >
            <Play className="h-3.5 w-3.5" />
            {paused ? 'Resume' : 'Speak'}
          </button>
          <button
            type="button"
            onClick={handlePause}
            disabled={!speaking || paused}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 px-3 py-2 text-xs font-medium text-slate-300 hover:bg-slate-800 disabled:opacity-40 transition-colors whitespace-nowrap"
          >
            <Pause className="h-3.5 w-3.5" />
            Pause
          </button>
          <button
            type="button"
            onClick={handleStop}
            disabled={!speaking && !paused}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 px-3 py-2 text-xs font-medium text-slate-300 hover:bg-slate-800 disabled:opacity-40 transition-colors whitespace-nowrap"
          >
            <Square className="h-3.5 w-3.5" />
            Stop
          </button>
          <button
            type="button"
            onClick={handleRepeat}
            disabled={!activeText.trim() || !voices.supported}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 px-3 py-2 text-xs font-medium text-slate-300 hover:bg-slate-800 disabled:opacity-40 transition-colors whitespace-nowrap"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Repeat
          </button>
        </div>

        <div className="flex items-center gap-3">
          <label htmlFor="speech-speed" className="text-xs text-slate-400 whitespace-nowrap">
            Speed: <span className="font-mono text-slate-200 tabular-nums">{rate.toFixed(1)}x</span>
          </label>
          <input
            id="speech-speed"
            type="range"
            min="0.6"
            max="1.5"
            step="0.1"
            value={rate}
            onChange={(e) => setRate(Number(e.target.value))}
            className="w-24 accent-indigo-500"
          />
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-slate-400">
        <span>
          en-IN voice: {voices.enInAvailable ? voices.enInVoiceName : 'Fallback browser voice'}
        </span>
        <span aria-hidden="true">·</span>
        <span>
          kn-IN voice: {voices.knInAvailable ? voices.knInVoiceName : 'Not installed in OS browser voices'}
        </span>
      </div>

      {speechError && (
        <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
          {speechError}
        </div>
      )}
    </div>
  );
};
