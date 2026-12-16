import React from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Database,
  FileVideo,
  FolderKanban,
  Hand,
  Video,
  XCircle,
} from 'lucide-react';
import type { ModelStatus, SystemStatusResponse } from '../types/ishara';

interface DashboardPageProps {
  systemStatus: SystemStatusResponse | null;
  loading: boolean;
  onNavigate: (tab: string) => void;
  onRefreshStatus: () => void;
}

export function renderModelStatusMeta(status: ModelStatus) {
  switch (status) {
    case 'MODEL_READY':
      return {
        label: 'MODEL_READY',
        colorClass: 'text-emerald-400',
        borderClass: 'border-emerald-500/30 bg-emerald-500/10',
        icon: CheckCircle2,
      };
    case 'MODEL_INCOMPATIBLE':
      return {
        label: 'MODEL_INCOMPATIBLE',
        colorClass: 'text-amber-400',
        borderClass: 'border-amber-500/30 bg-amber-500/10',
        icon: AlertTriangle,
      };
    case 'MODEL_ERROR':
      return {
        label: 'MODEL_ERROR',
        colorClass: 'text-red-400',
        borderClass: 'border-red-500/30 bg-red-500/10',
        icon: XCircle,
      };
    case 'MODEL_NOT_LOADED':
    default:
      return {
        label: 'MODEL_NOT_LOADED',
        colorClass: 'text-amber-300',
        borderClass: 'border-amber-500/25 bg-amber-500/10',
        icon: AlertTriangle,
      };
  }
}

export const DashboardPage: React.FC<DashboardPageProps> = ({
  systemStatus,
  loading,
  onNavigate,
  onRefreshStatus,
}) => {
  const dbConnected = Boolean(systemStatus?.mongodb.connected);
  const stats = systemStatus?.stats;

  const readinessItems = [
    {
      title: 'Static Gesture Readiness',
      subtitle: 'Single-hold ISL alphabets & numerals',
      data: systemStatus?.models.static,
    },
    {
      title: 'Dynamic Gesture Readiness',
      subtitle: 'Temporal sign sequences (BiLSTM / Transformer)',
      data: systemStatus?.models.dynamic,
    },
    {
      title: 'Continuous Translation Readiness',
      subtitle: '5-stage ISL grammar & EN/KN translation',
      data: systemStatus?.models.continuous,
    },
  ];

  return (
    <div className="space-y-8">
      {/* Hero Overview */}
      <section className="rounded-2xl border border-slate-800 bg-gradient-to-br from-[#0D1424] via-[#0F172A] to-[#131B36] p-6 lg:p-8">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-6">
          <div className="max-w-2xl space-y-3">
            <div className="text-xs font-medium text-indigo-400">
              Indian Sign Language Recognition &amp; Bilingual Translation Platform
            </div>
            <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-white">
              Breaking Communication Barriers Through AI
            </h1>
            <p className="text-sm sm:text-base text-slate-300 leading-relaxed">
              ISHARA captures two-hand landmarks, upper-body pose, and facial expression cues across a
              deterministic 176-dimensional pipeline, translating continuous ISL into English and Kannada text
              with speech output once trained models are loaded.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3 shrink-0">
            <button
              type="button"
              onClick={() => onNavigate('live')}
              className="inline-flex items-center gap-2 rounded-lg bg-gradient-to-r from-indigo-600 to-violet-600 px-4 py-2.5 text-sm font-semibold text-white hover:from-indigo-500 hover:to-violet-500 transition-all whitespace-nowrap"
            >
              <Video className="h-4 w-4" />
              Start Live Tracking
              <ArrowRight className="h-4 w-4" />
            </button>
            <button
              type="button"
              onClick={() => onNavigate('dataset')}
              className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-[#070B14]/70 px-4 py-2.5 text-sm font-medium text-slate-200 hover:bg-slate-800 transition-colors whitespace-nowrap"
            >
              <FolderKanban className="h-4 w-4 text-sky-400" />
              Collect ISL Dataset
            </button>
          </div>
        </div>
      </section>

      {/* Honest Database & System Telemetry KPIs */}
      <section aria-labelledby="db-metrics-heading" className="space-y-4">
        <div className="flex items-center justify-between gap-4">
          <div>
            <h2 id="db-metrics-heading" className="text-base font-semibold text-white">
              Live Database &amp; Platform Metrics
            </h2>
            <p className="text-xs text-slate-400">
              Directly queried from MongoDB Atlas ({systemStatus?.mongodb.dbName || 'ishara_db'}) and local runtime checks.
            </p>
          </div>
          <button
            type="button"
            onClick={onRefreshStatus}
            disabled={loading}
            className="rounded-lg border border-slate-800 bg-[#0D1424] px-3 py-1.5 text-xs font-medium text-slate-300 hover:bg-slate-800 disabled:opacity-50 transition-colors whitespace-nowrap"
          >
            {loading ? 'Refreshing...' : 'Refresh Status'}
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="rounded-xl border border-slate-800 bg-[#0D1424] p-5">
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span>Total Recognition Sessions</span>
              <Activity className="h-4 w-4 text-indigo-400" />
            </div>
            <div className="mt-3 text-2xl font-bold text-white font-mono tabular-nums">
              {dbConnected && stats?.recognitionSessions !== null ? stats?.recognitionSessions : '—'}
            </div>
            <div className="mt-1.5 text-xs text-slate-400">
              {dbConnected ? 'Persisted in recognition_history' : 'Requires MongoDB Atlas connection'}
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-[#0D1424] p-5">
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span>Total Uploaded Videos</span>
              <FileVideo className="h-4 w-4 text-sky-400" />
            </div>
            <div className="mt-3 text-2xl font-bold text-white font-mono tabular-nums">
              {dbConnected && stats?.uploadedVideos !== null ? stats?.uploadedVideos : '—'}
            </div>
            <div className="mt-1.5 text-xs text-slate-400">
              {dbConnected
                ? `Max ${systemStatus?.config.maxVideoMb ?? 50} MB · ephemeral retention`
                : 'Requires MongoDB Atlas connection'}
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-[#0D1424] p-5">
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span>Dataset Sample Count</span>
              <Hand className="h-4 w-4 text-violet-400" />
            </div>
            <div className="mt-3 text-2xl font-bold text-white font-mono tabular-nums">
              {dbConnected && stats?.datasetSamples !== null ? stats?.datasetSamples : '—'}
            </div>
            <div className="mt-1.5 text-xs text-slate-400">
              {dbConnected
                ? `${stats?.datasetLabels ?? 0} ISL labels registered`
                : 'Zero fabricated samples · DB disconnected'}
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-[#0D1424] p-5">
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span>MongoDB Atlas Status</span>
              <Database className="h-4 w-4 text-slate-400" />
            </div>
            <div className="mt-3 flex items-center gap-2">
              {dbConnected ? (
                <CheckCircle2 className="h-5 w-5 text-emerald-400 shrink-0" />
              ) : (
                <AlertTriangle className="h-5 w-5 text-amber-400 shrink-0" />
              )}
              <span
                className={`text-sm font-semibold font-mono ${
                  dbConnected ? 'text-emerald-400' : 'text-amber-300'
                }`}
              >
                {systemStatus?.mongodb.status || 'CHECKING'}
              </span>
            </div>
            <p className="mt-1.5 text-xs text-slate-400 line-clamp-2">
              {systemStatus?.mongodb.message || 'Checking server-side connection...'}
            </p>
          </div>
        </div>
      </section>

      {/* AI Model Readiness (Strictly Separate from Application Readiness) */}
      <section aria-labelledby="readiness-heading" className="space-y-4">
        <div>
          <h2 id="readiness-heading" className="text-base font-semibold text-white">
            AI Model Loading &amp; Pipeline Readiness
          </h2>
          <p className="text-xs text-slate-400">
            Application UI and MediaPipe landmark capture operate independently of trained model weights. Missing models never fall back to synthetic predictions.
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          {readinessItems.map((item) => {
            const status = item.data?.status || 'MODEL_NOT_LOADED';
            const meta = renderModelStatusMeta(status);
            const Icon = meta.icon;
            return (
              <div key={item.title} className="rounded-xl border border-slate-800 bg-[#0D1424] p-5 space-y-3">
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <h3 className="text-sm font-semibold text-white">{item.title}</h3>
                    <p className="text-xs text-slate-400 mt-0.5">{item.subtitle}</p>
                  </div>
                </div>
                <div
                  className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-mono font-medium ${meta.borderClass} ${meta.colorClass}`}
                >
                  <Icon className="h-3.5 w-3.5 shrink-0" />
                  <span>{meta.label}</span>
                </div>
                <p className="text-xs text-slate-400 leading-relaxed">
                  {item.data?.message || 'Inspecting ISL_MODEL_PATH...'}
                </p>
                {item.data?.version && (
                  <div className="text-xs font-mono text-slate-300">Version: {item.data.version}</div>
                )}
              </div>
            );
          })}
        </div>
      </section>

      {/* Recent Recognition Activity */}
      <section aria-labelledby="recent-heading" className="rounded-xl border border-slate-800 bg-[#0D1424] overflow-hidden">
        <div className="flex items-center justify-between gap-4 px-5 py-4 border-b border-slate-800">
          <div>
            <h2 id="recent-heading" className="text-sm font-semibold text-white">
              Recent Recognition Activity
            </h2>
            <p className="text-xs text-slate-400">Latest recorded sessions from recognition_history</p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('history')}
            className="text-xs font-medium text-indigo-400 hover:text-indigo-300 transition-colors whitespace-nowrap"
          >
            View All History
          </button>
        </div>

        {!dbConnected ? (
          <div className="p-6 text-center space-y-2">
            <p className="text-sm text-slate-300">MongoDB Atlas is not connected yet.</p>
            <p className="text-xs text-slate-400 max-w-lg mx-auto">
              Configure <code className="font-mono text-indigo-300">MONGODB_URI</code> in your server environment
              to store and review recognition sessions in <code className="font-mono text-indigo-300">ishara_db</code>.
            </p>
          </div>
        ) : !stats?.recentActivity || stats.recentActivity.length === 0 ? (
          <div className="p-6 text-center space-y-3">
            <p className="text-sm text-slate-300">No recognition sessions logged yet.</p>
            <button
              type="button"
              onClick={() => onNavigate('live')}
              className="rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-500 transition-colors"
            >
              Open Live Recognition
            </button>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-[#070B14] text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="px-4 py-3 font-medium">Session ID</th>
                  <th className="px-4 py-3 font-medium">Timestamp</th>
                  <th className="px-4 py-3 font-medium">Input Type</th>
                  <th className="px-4 py-3 font-medium">Status</th>
                  <th className="px-4 py-3 font-medium">Output</th>
                  <th className="px-4 py-3 font-medium text-right">Frames</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {stats.recentActivity.map((row) => (
                  <tr key={row.sessionId} className="hover:bg-slate-800/30 transition-colors">
                    <td className="px-4 py-3 font-mono text-slate-200">{row.sessionId}</td>
                    <td className="px-4 py-3 font-mono text-slate-400 tabular-nums">
                      {new Date(row.timestamp).toLocaleString()}
                    </td>
                    <td className="px-4 py-3 text-slate-300">{row.inputType}</td>
                    <td className="px-4 py-3 font-mono text-amber-300">{row.processingStatus}</td>
                    <td className="px-4 py-3 text-slate-300 max-w-xs truncate">
                      {row.englishText || row.recognizedGlosses.join(' ') || 'Landmarks captured (awaiting trained model)'}
                    </td>
                    <td className="px-4 py-3 font-mono text-right text-slate-300 tabular-nums">
                      {row.frameCount}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
};
