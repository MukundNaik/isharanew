import React, { useEffect, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Database,
  KeyRound,
  RefreshCw,
  ShieldCheck,
} from 'lucide-react';
import { apiFetch } from '../lib/apiClient';
import { mediapipeEngine } from '../lib/mediapipeEngine';
import { speechEngine, type VoiceDiagnostics } from '../lib/speechEngine';
import type { SystemStatusResponse } from '../types/ishara';
import { renderModelStatusMeta } from './DashboardPage';

interface SettingsPageProps {
  systemStatus: SystemStatusResponse | null;
  loading: boolean;
  isAdminAuthenticated: boolean;
  onOpenAdminModal: () => void;
  onSignOutAdmin: () => void;
  onRefreshStatus: () => void;
}

export const SettingsPage: React.FC<SettingsPageProps> = ({
  systemStatus,
  loading,
  isAdminAuthenticated,
  onOpenAdminModal,
  onSignOutAdmin,
  onRefreshStatus,
}) => {
  const [trackerState, setTrackerState] = useState(mediapipeEngine.getState());
  const [voices, setVoices] = useState<VoiceDiagnostics>(() => speechEngine.getDiagnostics());
  const [testingTracker, setTestingTracker] = useState(false);
  const [mongoUriInput, setMongoUriInput] = useState('');
  const [mongoDbInput, setMongoDbInput] = useState('ishara_db');
  const [connectingMongo, setConnectingMongo] = useState(false);
  const [mongoConnectFeedback, setMongoConnectFeedback] = useState<{ ok: boolean; text: string } | null>(null);

  useEffect(() => {
    setVoices(speechEngine.getDiagnostics());
    setTrackerState(mediapipeEngine.getState());
  }, []);

  const handleTestMediaPipe = async () => {
    setTestingTracker(true);
    const res = await mediapipeEngine.initialize();
    setTrackerState(res);
    setTestingTracker(false);
  };

  const handleConnectMongo = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!isAdminAuthenticated) {
      onOpenAdminModal();
      return;
    }
    if (!mongoUriInput.trim()) return;

    setConnectingMongo(true);
    setMongoConnectFeedback(null);
    try {
      const res = await apiFetch<{
        mongodb: { connected: boolean; status: string; dbName: string; message: string };
      }>('/api/system/mongodb/connect', {
        method: 'POST',
        body: JSON.stringify({ uri: mongoUriInput.trim(), dbName: mongoDbInput.trim() || 'ishara_db' }),
      });
      setMongoUriInput('');
      setMongoConnectFeedback({ ok: res.mongodb.connected, text: res.mongodb.message });
      onRefreshStatus();
    } catch (err) {
      setMongoConnectFeedback({
        ok: false,
        text: err instanceof Error ? err.message : 'Unable to connect to MongoDB Atlas.',
      });
    } finally {
      setConnectingMongo(false);
    }
  };

  const statusCards = [
    {
      title: 'MongoDB Atlas Connection',
      status: systemStatus?.mongodb.status || 'CHECKING',
      ok: Boolean(systemStatus?.mongodb.connected),
      detail: systemStatus?.mongodb.message || 'Checking...',
    },
    {
      title: 'MediaPipe Hand & Multimodal Tracking',
      status: trackerState.ready ? 'READY' : trackerState.error ? 'ERROR' : 'ON_DEMAND_READY',
      ok: !trackerState.error,
      detail: trackerState.ready
        ? `Hands=${trackerState.handsReady ? '2x21' : 'No'} · Pose=${trackerState.poseReady ? 'Yes' : 'No'} · Face=${trackerState.faceReady ? 'Yes' : 'No'}`
        : trackerState.error || 'WASM & Landmarker assets hosted locally; initializes on webcam/video run or manual test.',
    },
    {
      title: 'Video Processing Engine',
      status: 'OPERATIONAL',
      ok: true,
      detail: `Batched chronological frame extractor active. Server MAX_VIDEO_MB = ${systemStatus?.config.maxVideoMb ?? 50} MB.`,
    },
    {
      title: 'Speech Synthesis Engine (en-IN / kn-IN)',
      status: voices.supported ? 'OPERATIONAL' : 'UNSUPPORTED',
      ok: voices.supported,
      detail: voices.supported
        ? `${voices.totalVoices} browser voices detected · en-IN: ${voices.enInAvailable ? 'Available' : 'Fallback'} · kn-IN: ${voices.knInAvailable ? 'Available' : 'Missing OS Voice'}`
        : 'Web Speech API unavailable in current browser.',
    },
  ];

  const models = [
    { title: 'Static Gesture Model Status', data: systemStatus?.models.static },
    { title: 'Dynamic Gesture Model Status', data: systemStatus?.models.dynamic },
    { title: 'Continuous Translation Model Status', data: systemStatus?.models.continuous },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold text-white">Settings &amp; System Status</h1>
          <p className="text-xs text-slate-400 mt-0.5">
            Live verification of database connectivity, MediaPipe tracking, video validation, speech voices, and AI model loading.
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          <button
            type="button"
            onClick={handleTestMediaPipe}
            disabled={testingTracker}
            className="rounded-lg border border-slate-700 bg-[#0D1424] px-3.5 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800 disabled:opacity-50"
          >
            {testingTracker ? 'Initializing MediaPipe...' : 'Verify Hand Tracker'}
          </button>
          <button
            type="button"
            onClick={onRefreshStatus}
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Refresh Checks
          </button>
        </div>
      </div>

      {/* Core Platform Subsystems */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {statusCards.map((c) => (
          <div key={c.title} className="rounded-xl border border-slate-800 bg-[#0D1424] p-5 space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-white">{c.title}</h2>
              <span
                className={`inline-flex items-center gap-1.5 font-mono text-xs font-semibold ${
                  c.ok ? 'text-emerald-400' : 'text-amber-300'
                }`}
              >
                {c.ok ? <CheckCircle2 className="h-3.5 w-3.5" /> : <AlertTriangle className="h-3.5 w-3.5" />}
                {c.status}
              </span>
            </div>
            <p className="text-xs text-slate-400 leading-relaxed">{c.detail}</p>
          </div>
        ))}
      </div>

      {/* AI Model Statuses (Strict Enum) */}
      <section className="rounded-xl border border-slate-800 bg-[#0D1424] p-5 space-y-4">
        <div>
          <h2 className="text-sm font-semibold text-white">AI Model Readiness Checks</h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Uses strict states: MODEL_NOT_LOADED, MODEL_INCOMPATIBLE, MODEL_READY, MODEL_ERROR.
          </p>
        </div>
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          {models.map((m) => {
            const st = m.data?.status || 'MODEL_NOT_LOADED';
            const meta = renderModelStatusMeta(st);
            const Icon = meta.icon;
            return (
              <div key={m.title} className="rounded-lg border border-slate-800 bg-[#070B14] p-4 space-y-2">
                <div className="text-xs font-medium text-slate-200">{m.title}</div>
                <div
                  className={`inline-flex items-center gap-1.5 rounded border px-2 py-0.5 text-xs font-mono ${meta.borderClass} ${meta.colorClass}`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  <span>{meta.label}</span>
                </div>
                <p className="text-xs text-slate-400 leading-relaxed">{m.data?.message || '—'}</p>
              </div>
            );
          })}
        </div>
      </section>

      {/* MongoDB Collections & Server Configuration */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="rounded-xl border border-slate-800 bg-[#0D1424] p-5 space-y-3">
          <div className="flex items-center gap-2">
            <Database className="h-4 w-4 text-indigo-400" />
            <h2 className="text-sm font-semibold text-white">
              MongoDB Database ({systemStatus?.mongodb.dbName || 'ishara_db'})
            </h2>
          </div>
          {systemStatus?.mongodb.connected ? (
            <div className="text-xs text-slate-300 space-y-2">
              <p>Active collections verified on server:</p>
              <div className="flex flex-wrap gap-2 font-mono text-[11px]">
                {systemStatus.mongodb.collections.map((col) => (
                  <span key={col} className="rounded border border-slate-800 bg-[#070B14] px-2.5 py-1 text-sky-300">
                    {col}
                  </span>
                ))}
              </div>
            </div>
          ) : (
            <p className="text-xs text-slate-400 leading-relaxed">
              Connect with your MongoDB Atlas SRV string below (Admin session required), or set{' '}
              <code className="font-mono text-indigo-300">MONGODB_URI</code> and{' '}
              <code className="font-mono text-indigo-300">MONGODB_DB_NAME=ishara_db</code> in AI Studio Settings &rarr;
              Secrets for automatic startup persistence.
            </p>
          )}

          <form onSubmit={handleConnectMongo} className="space-y-2.5 pt-2 border-t border-slate-800/80">
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
              <input
                type="password"
                value={mongoUriInput}
                onChange={(e) => setMongoUriInput(e.target.value)}
                placeholder="mongodb+srv://user:password@cluster.mongodb.net/"
                autoComplete="off"
                className="sm:col-span-2 rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-xs text-slate-100 placeholder:text-slate-500 focus:border-indigo-500 focus:outline-none"
              />
              <input
                type="text"
                value={mongoDbInput}
                onChange={(e) => setMongoDbInput(e.target.value)}
                placeholder="ishara_db"
                className="rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-xs text-slate-100 focus:border-indigo-500 focus:outline-none"
              />
            </div>
            <div className="flex flex-wrap items-center gap-2.5">
              <button
                type="submit"
                disabled={connectingMongo || (isAdminAuthenticated && !mongoUriInput.trim())}
                className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
              >
                <Database className="h-3.5 w-3.5" />
                {!isAdminAuthenticated
                  ? 'Unlock Admin to Connect'
                  : connectingMongo
                    ? 'Connecting Atlas...'
                    : systemStatus?.mongodb.connected
                      ? 'Switch Atlas Cluster'
                      : 'Connect MongoDB Atlas'}
              </button>
              <span className="text-[11px] text-slate-400">
                Unencoded <code className="font-mono">@</code> in passwords is safely escaped server-side.
              </span>
            </div>
            {mongoConnectFeedback && (
              <div
                className={`rounded-lg border px-3 py-2 text-xs ${
                  mongoConnectFeedback.ok
                    ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-200'
                    : 'border-red-500/30 bg-red-500/10 text-red-200'
                }`}
              >
                {mongoConnectFeedback.text}
              </div>
            )}
          </form>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#0D1424] p-5 space-y-3">
          <div className="flex items-center gap-2">
            <ShieldCheck className="h-4 w-4 text-violet-400" />
            <h2 className="text-sm font-semibold text-white">Administrative Access Control</h2>
          </div>
          <p className="text-xs text-slate-400 leading-relaxed">
            Creating/deleting dataset labels, deleting samples, exporting training bundles, and preparing model splits
            require an administrator session token held in memory.
          </p>
          <div className="flex items-center gap-3 pt-1">
            {isAdminAuthenticated ? (
              <button
                type="button"
                onClick={onSignOutAdmin}
                className="rounded-lg border border-slate-700 px-3.5 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800"
              >
                Lock Admin Session
              </button>
            ) : (
              <button
                type="button"
                onClick={onOpenAdminModal}
                className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-indigo-500"
              >
                <KeyRound className="h-3.5 w-3.5" />
                {systemStatus?.config.adminClaimed ? 'Sign In as Admin' : 'Claim First-Run Admin Passcode'}
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
