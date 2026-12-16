import React, { useState } from 'react';
import { KeyRound, ShieldCheck, X } from 'lucide-react';
import { apiFetch, setAdminBearerToken } from '../lib/apiClient';

interface AdminAuthModalProps {
  open: boolean;
  claimed: boolean;
  envConfigured: boolean;
  onClose: () => void;
  onAuthenticated: () => void;
}

export const AdminAuthModal: React.FC<AdminAuthModalProps> = ({
  open,
  claimed,
  envConfigured,
  onClose,
  onAuthenticated,
}) => {
  const [passcode, setPasscode] = useState('');
  const [confirmPasscode, setConfirmPasscode] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!open) return null;

  const isClaimFlow = !claimed && !envConfigured;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);

    if (isClaimFlow) {
      if (passcode.length < 8) {
        setError('Passcode must be at least 8 characters.');
        return;
      }
      if (passcode !== confirmPasscode) {
        setError('Passcodes do not match.');
        return;
      }
    }

    setLoading(true);
    try {
      const endpoint = isClaimFlow ? '/api/admin/claim' : '/api/admin/login';
      const res = await apiFetch<{ token: string }>(endpoint, {
        method: 'POST',
        body: JSON.stringify({ passcode }),
      });
      setAdminBearerToken(res.token);
      setPasscode('');
      setConfirmPasscode('');
      onAuthenticated();
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Authentication failed.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-sm p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="admin-modal-title"
    >
      <div className="w-full max-w-md rounded-xl border border-slate-800 bg-[#0D1424] p-6 shadow-2xl">
        <div className="flex items-start justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-indigo-500/15 text-indigo-400">
              {isClaimFlow ? <ShieldCheck className="h-5 w-5" /> : <KeyRound className="h-5 w-5" />}
            </div>
            <div>
              <h2 id="admin-modal-title" className="text-base font-semibold text-white">
                {isClaimFlow ? 'Set Dataset Administrator Passcode' : 'Administrator Sign In'}
              </h2>
              <p className="text-xs text-slate-400 mt-0.5">
                {isClaimFlow
                  ? 'First-run setup: claim administrative access for label creation, deletion, and model registry.'
                  : 'Required for label management, sample deletion, training split prep, and exports.'}
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white transition-colors"
            aria-label="Close modal"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="mt-5 space-y-4">
          <div>
            <label htmlFor="admin-passcode" className="block text-xs font-medium text-slate-300 mb-1.5">
              {isClaimFlow ? 'New Administrator Passcode (min 8 chars)' : 'Administrator Passcode'}
            </label>
            <input
              id="admin-passcode"
              type="password"
              value={passcode}
              onChange={(e) => setPasscode(e.target.value)}
              placeholder="Enter passcode"
              required
              autoFocus
              className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-sm text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
            />
          </div>

          {isClaimFlow && (
            <div>
              <label htmlFor="admin-passcode-confirm" className="block text-xs font-medium text-slate-300 mb-1.5">
                Confirm Passcode
              </label>
              <input
                id="admin-passcode-confirm"
                type="password"
                value={confirmPasscode}
                onChange={(e) => setConfirmPasscode(e.target.value)}
                placeholder="Re-enter passcode"
                required
                className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-sm text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
              />
            </div>
          )}

          {error && (
            <div className="rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-300">
              {error}
            </div>
          )}

          <div className="flex items-center justify-end gap-3 pt-1">
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg border border-slate-700 px-4 py-2 text-xs font-medium text-slate-300 hover:bg-slate-800 transition-colors whitespace-nowrap"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={loading}
              className="rounded-lg bg-gradient-to-r from-indigo-600 to-violet-600 px-4 py-2 text-xs font-semibold text-white hover:from-indigo-500 hover:to-violet-500 disabled:opacity-50 transition-all whitespace-nowrap"
            >
              {loading ? 'Verifying...' : isClaimFlow ? 'Claim Admin Access' : 'Unlock Admin Tools'}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
};
