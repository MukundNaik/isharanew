import React, { useCallback, useEffect, useState } from 'react';
import {
  AlertTriangle,
  Download,
  Eye,
  Lock,
  Search,
  Trash2,
} from 'lucide-react';
import { apiFetch } from '../lib/apiClient';
import type { RecognitionHistoryRecord, SystemStatusResponse } from '../types/ishara';

interface HistoryPageProps {
  systemStatus: SystemStatusResponse | null;
  isAdminAuthenticated: boolean;
  onOpenAdminModal: () => void;
  onRefreshStatus: () => void;
}

export const HistoryPage: React.FC<HistoryPageProps> = ({
  systemStatus,
  isAdminAuthenticated,
  onOpenAdminModal,
  onRefreshStatus,
}) => {
  const [records, setRecords] = useState<RecognitionHistoryRecord[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [search, setSearch] = useState('');
  const [inputType, setInputType] = useState('all');
  const [statusFilter, setStatusFilter] = useState('all');
  const [selectedRecord, setSelectedRecord] = useState<RecognitionHistoryRecord | null>(null);

  const fetchHistory = useCallback(async () => {
    if (!systemStatus?.mongodb.connected) {
      setRecords([]);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const params = new URLSearchParams();
      if (search.trim()) params.set('q', search.trim());
      if (inputType !== 'all') params.set('inputType', inputType);
      if (statusFilter !== 'all') params.set('status', statusFilter);

      const res = await apiFetch<{ records: RecognitionHistoryRecord[] }>(
        `/api/history?${params.toString()}`
      );
      setRecords(res.records);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load history.');
    } finally {
      setLoading(false);
    }
  }, [inputType, search, statusFilter, systemStatus?.mongodb.connected]);

  useEffect(() => {
    fetchHistory();
  }, [fetchHistory]);

  const handleDelete = async (sessionId: string) => {
    if (!isAdminAuthenticated) {
      onOpenAdminModal();
      return;
    }
    try {
      await apiFetch(`/api/history/${encodeURIComponent(sessionId)}`, { method: 'DELETE' });
      if (selectedRecord?.sessionId === sessionId) setSelectedRecord(null);
      await fetchHistory();
      onRefreshStatus();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete record.');
    }
  };

  const handleExport = () => {
    const blob = new Blob([JSON.stringify(records, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `ishara_recognition_history_${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold text-white">Recognition History</h1>
          <p className="text-xs text-slate-400 mt-0.5">
            Session transcripts and landmark extraction logs persisted in MongoDB Atlas (ishara_db).
          </p>
        </div>

        <button
          type="button"
          onClick={handleExport}
          disabled={records.length === 0}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-[#0D1424] px-3.5 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800 disabled:opacity-40 transition-colors whitespace-nowrap"
        >
          <Download className="h-3.5 w-3.5" />
          Export Transcripts JSON
        </button>
      </div>

      {/* Retention Policy Notice */}
      <div className="rounded-xl border border-slate-800 bg-[#0D1424] px-4 py-3 text-xs text-slate-300">
        <strong>Privacy &amp; Retention Policy:</strong> Uploaded videos are validated transiently and never stored
        indefinitely on the server. Only session metadata, 176-dim extraction counts, and confirmed transcripts are
        logged in <code className="font-mono text-indigo-300">recognition_history</code>.
      </div>

      {/* Search & Filters */}
      <div className="flex flex-wrap items-center gap-3">
        <div className="relative flex-1 min-w-[220px]">
          <Search className="h-4 w-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search by session ID, gloss, English, or Kannada..."
            className="w-full rounded-lg border border-slate-800 bg-[#0D1424] pl-9 pr-3 py-2 text-xs text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
          />
        </div>

        <select
          aria-label="Filter by input type"
          value={inputType}
          onChange={(e) => setInputType(e.target.value)}
          className="rounded-lg border border-slate-800 bg-[#0D1424] px-3 py-2 text-xs text-slate-200"
        >
          <option value="all">All Input Types</option>
          <option value="webcam">Webcam</option>
          <option value="video_upload">Video Upload</option>
          <option value="continuous_pipeline">Continuous Pipeline</option>
        </select>

        <select
          aria-label="Filter by processing status"
          value={statusFilter}
          onChange={(e) => setStatusFilter(e.target.value)}
          className="rounded-lg border border-slate-800 bg-[#0D1424] px-3 py-2 text-xs text-slate-200"
        >
          <option value="all">All Statuses</option>
          <option value="RECOGNIZED">RECOGNIZED</option>
          <option value="LANDMARKS_EXTRACTED_ONLY">LANDMARKS_EXTRACTED_ONLY</option>
          <option value="MODEL_NOT_LOADED">MODEL_NOT_LOADED</option>
          <option value="UNKNOWN_SIGN">UNKNOWN_SIGN</option>
        </select>
      </div>

      {error && (
        <div className="rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-xs text-red-200 flex items-center gap-2">
          <AlertTriangle className="h-4 w-4 shrink-0 text-red-400" />
          <span>{error}</span>
        </div>
      )}

      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        <div className="xl:col-span-2 rounded-xl border border-slate-800 bg-[#0D1424] overflow-hidden">
          {!systemStatus?.mongodb.connected ? (
            <div className="p-8 text-center space-y-2">
              <p className="text-sm font-medium text-slate-200">MongoDB Atlas Not Connected</p>
              <p className="text-xs text-slate-400">
                Configure <code className="font-mono text-indigo-300">MONGODB_URI</code> to query and manage persisted recognition sessions.
              </p>
            </div>
          ) : loading ? (
            <div className="p-8 text-center text-xs text-slate-400">Loading history records...</div>
          ) : records.length === 0 ? (
            <div className="p-8 text-center text-xs text-slate-400">
              No matching recognition sessions found in MongoDB.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-[#070B14] text-slate-400 border-b border-slate-800">
                  <tr>
                    <th className="px-4 py-3 font-medium">Session ID</th>
                    <th className="px-4 py-3 font-medium">Date &amp; Time</th>
                    <th className="px-4 py-3 font-medium">Input</th>
                    <th className="px-4 py-3 font-medium">Status</th>
                    <th className="px-4 py-3 font-medium">Language</th>
                    <th className="px-4 py-3 font-medium text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {records.map((rec) => (
                    <tr
                      key={rec.sessionId}
                      className={`hover:bg-slate-800/30 ${
                        selectedRecord?.sessionId === rec.sessionId ? 'bg-indigo-600/15' : ''
                      }`}
                    >
                      <td className="px-4 py-3 font-mono text-slate-200">{rec.sessionId}</td>
                      <td className="px-4 py-3 font-mono text-slate-400 tabular-nums">
                        {new Date(rec.timestamp).toLocaleString()}
                      </td>
                      <td className="px-4 py-3 text-slate-300">{rec.inputType}</td>
                      <td className="px-4 py-3 font-mono text-amber-300">{rec.processingStatus}</td>
                      <td className="px-4 py-3 text-slate-300">{rec.outputLanguage}</td>
                      <td className="px-4 py-3 text-right space-x-1 whitespace-nowrap">
                        <button
                          type="button"
                          onClick={() => setSelectedRecord(rec)}
                          className="inline-flex items-center rounded p-1.5 text-slate-300 hover:bg-slate-800"
                          title="Inspect details"
                        >
                          <Eye className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          onClick={() => handleDelete(rec.sessionId)}
                          className="inline-flex items-center rounded p-1.5 text-red-400 hover:bg-red-500/15"
                          title={isAdminAuthenticated ? 'Delete record' : 'Admin required to delete'}
                        >
                          {isAdminAuthenticated ? <Trash2 className="h-3.5 w-3.5" /> : <Lock className="h-3.5 w-3.5" />}
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {/* Record Details Inspector */}
        <div className="rounded-xl border border-slate-800 bg-[#0D1424] p-5 space-y-4">
          <h2 className="text-sm font-semibold text-white">Session Details</h2>
          {selectedRecord ? (
            <div className="space-y-3 text-xs">
              <div className="grid grid-cols-2 gap-2">
                <div className="rounded border border-slate-800 bg-[#070B14] p-2.5">
                  <div className="text-slate-400">Session ID</div>
                  <div className="font-mono text-white mt-0.5">{selectedRecord.sessionId}</div>
                </div>
                <div className="rounded border border-slate-800 bg-[#070B14] p-2.5">
                  <div className="text-slate-400">Model Version</div>
                  <div className="font-mono text-white mt-0.5">{selectedRecord.modelVersion || 'None'}</div>
                </div>
                <div className="rounded border border-slate-800 bg-[#070B14] p-2.5">
                  <div className="text-slate-400">Frames</div>
                  <div className="font-mono text-white mt-0.5 tabular-nums">{selectedRecord.frameCount}</div>
                </div>
                <div className="rounded border border-slate-800 bg-[#070B14] p-2.5">
                  <div className="text-slate-400">Duration</div>
                  <div className="font-mono text-white mt-0.5 tabular-nums">{selectedRecord.durationMs} ms</div>
                </div>
              </div>

              <div className="rounded border border-slate-800 bg-[#070B14] p-3">
                <div className="text-slate-400 mb-1">Recognized Glosses</div>
                <div className="font-mono text-slate-200">
                  {selectedRecord.recognizedGlosses.length > 0
                    ? selectedRecord.recognizedGlosses.join(' ')
                    : '—'}
                </div>
              </div>

              <div className="rounded border border-slate-800 bg-[#070B14] p-3">
                <div className="text-slate-400 mb-1">English Output</div>
                <div className="text-slate-200">{selectedRecord.englishText || '—'}</div>
              </div>

              <div className="rounded border border-slate-800 bg-[#070B14] p-3">
                <div className="text-slate-400 mb-1">Kannada Output</div>
                <div className="text-slate-200">{selectedRecord.kannadaText || '—'}</div>
              </div>

              {selectedRecord.notes && (
                <div className="text-[11px] text-slate-400">{selectedRecord.notes}</div>
              )}
            </div>
          ) : (
            <p className="text-xs text-slate-400">Select a session row to inspect full details.</p>
          )}
        </div>
      </div>
    </div>
  );
};
