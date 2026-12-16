import { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  BookOpen,
  Cpu,
  FileVideo,
  FolderKanban,
  History,
  Info,
  KeyRound,
  LayoutDashboard,
  Menu,
  Settings,
  ShieldCheck,
  Video,
  Workflow,
  X,
} from 'lucide-react';
import { AdminAuthModal } from './components/AdminAuthModal';
import { IsharaLogo } from './components/IsharaLogo';
import { apiFetch, setAdminBearerToken } from './lib/apiClient';
import { AboutPage } from './pages/AboutPage';
import { ContinuousTranslationPage } from './pages/ContinuousTranslationPage';
import { DashboardPage } from './pages/DashboardPage';
import { DatasetCollectionPage } from './pages/DatasetCollectionPage';
import { HistoryPage } from './pages/HistoryPage';
import { LearnIslPage } from './pages/LearnIslPage';
import { LiveRecognitionPage } from './pages/LiveRecognitionPage';
import { ModelTrainingPage } from './pages/ModelTrainingPage';
import { RecordedVideoPage } from './pages/RecordedVideoPage';
import { SettingsPage } from './pages/SettingsPage';
import type { SystemStatusResponse } from './types/ishara';

type NavTabId =
  | 'dashboard'
  | 'live'
  | 'video'
  | 'dataset'
  | 'continuous'
  | 'training'
  | 'learn'
  | 'history'
  | 'settings'
  | 'about';

const NAV_ITEMS: Array<{ id: NavTabId; label: string; icon: typeof LayoutDashboard }> = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'live', label: 'Live Recognition', icon: Video },
  { id: 'video', label: 'Recorded Video', icon: FileVideo },
  { id: 'dataset', label: 'ISL Dataset', icon: FolderKanban },
  { id: 'continuous', label: 'Translation Engine', icon: Workflow },
  { id: 'training', label: 'Model Training', icon: Cpu },
  { id: 'learn', label: 'Learn ISL', icon: BookOpen },
  { id: 'history', label: 'History', icon: History },
  { id: 'settings', label: 'Settings & Status', icon: Settings },
  { id: 'about', label: 'About Project', icon: Info },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<NavTabId>('dashboard');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [systemStatus, setSystemStatus] = useState<SystemStatusResponse | null>(null);
  const [loadingStatus, setLoadingStatus] = useState(false);

  const [adminModalOpen, setAdminModalOpen] = useState(false);
  const [isAdminAuthenticated, setIsAdminAuthenticated] = useState(false);
  const [adminEnvConfigured, setAdminEnvConfigured] = useState(false);

  const refreshSystemStatus = useCallback(async () => {
    setLoadingStatus(true);
    try {
      const [status, admin] = await Promise.all([
        apiFetch<SystemStatusResponse>('/api/system/status'),
        apiFetch<{ authenticated: boolean; envPasscodeConfigured: boolean }>('/api/admin/status'),
      ]);
      setSystemStatus(status);
      setIsAdminAuthenticated(admin.authenticated);
      setAdminEnvConfigured(admin.envPasscodeConfigured);
    } catch {
      // Keep previous status if transient error
    } finally {
      setLoadingStatus(false);
    }
  }, []);

  useEffect(() => {
    refreshSystemStatus();
    const sessionId =
      typeof crypto !== 'undefined' && crypto.randomUUID
        ? `WEB-${crypto.randomUUID().slice(0, 8)}`
        : `WEB-${Date.now()}`;
    apiFetch('/api/sessions/ping', {
      method: 'POST',
      body: JSON.stringify({ sessionId, clientType: 'web_browser' }),
    }).catch(() => {});
  }, [refreshSystemStatus]);

  const handleNavigate = (tab: string) => {
    setActiveTab(tab as NavTabId);
    setMobileMenuOpen(false);
  };

  const handleSignOutAdmin = () => {
    setAdminBearerToken(null);
    setIsAdminAuthenticated(false);
  };

  const activeNavMeta = NAV_ITEMS.find((n) => n.id === activeTab) || NAV_ITEMS[0];

  return (
    <div className="min-h-screen bg-[#070B14] text-slate-100 flex">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex lg:w-64 lg:flex-col lg:fixed lg:inset-y-0 border-r border-slate-800/90 bg-[#0A0F1D]">
        <div className="flex items-center gap-3 px-5 py-5 border-b border-slate-800/80">
          <IsharaLogo size={36} />
          <div className="min-w-0">
            <div className="text-base font-extrabold tracking-tight text-white">ISHARA</div>
            <div className="text-[11px] text-slate-400 truncate">ISL Recognition AI</div>
          </div>
        </div>

        <nav className="flex-1 overflow-y-auto px-3 py-4 space-y-1" aria-label="Primary navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleNavigate(item.id)}
                className={`w-full flex items-center gap-3 rounded-lg px-3 py-2.5 text-xs font-medium transition-colors whitespace-nowrap ${
                  active
                    ? 'bg-gradient-to-r from-indigo-600/25 to-violet-600/15 text-white border border-indigo-500/30'
                    : 'text-slate-400 hover:bg-slate-800/50 hover:text-slate-100 border border-transparent'
                }`}
              >
                <Icon className={`h-4 w-4 shrink-0 ${active ? 'text-indigo-400' : 'text-slate-500'}`} />
                <span className="truncate">{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="p-4 border-t border-slate-800/80 text-[11px] text-slate-400 space-y-1.5">
          <div className="flex items-center justify-between">
            <span>MongoDB</span>
            <span className={`font-mono ${systemStatus?.mongodb.connected ? 'text-emerald-400' : 'text-amber-300'}`}>
              {systemStatus?.mongodb.status || 'CHECKING'}
            </span>
          </div>
          <div className="flex items-center justify-between">
            <span>AI Model</span>
            <span
              className={`font-mono ${
                systemStatus?.models.continuous.status === 'MODEL_READY' ? 'text-emerald-400' : 'text-amber-300'
              }`}
            >
              {systemStatus?.models.continuous.status || 'MODEL_NOT_LOADED'}
            </span>
          </div>
        </div>
      </aside>

      {/* Mobile Drawer */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-40 lg:hidden flex">
          <div
            className="fixed inset-0 bg-black/70"
            onClick={() => setMobileMenuOpen(false)}
            aria-hidden="true"
          />
          <aside className="relative w-64 max-w-[80vw] bg-[#0A0F1D] border-r border-slate-800 flex flex-col z-50">
            <div className="flex items-center justify-between px-4 py-4 border-b border-slate-800">
              <div className="flex items-center gap-2.5">
                <IsharaLogo size={30} />
                <span className="text-sm font-bold text-white">ISHARA</span>
              </div>
              <button
                type="button"
                onClick={() => setMobileMenuOpen(false)}
                className="p-1.5 rounded-lg text-slate-400 hover:text-white"
                aria-label="Close navigation menu"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <nav className="flex-1 overflow-y-auto p-3 space-y-1">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => handleNavigate(item.id)}
                    className={`w-full flex items-center gap-3 rounded-lg px-3 py-2.5 text-xs font-medium ${
                      active ? 'bg-indigo-600/20 text-white' : 'text-slate-400 hover:text-white'
                    }`}
                  >
                    <Icon className="h-4 w-4 shrink-0" />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </nav>
          </aside>
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex-1 lg:pl-64 flex flex-col min-w-0">
        {/* Top Bar Contract: Breadcrumb / Current View — Primary Action */}
        <header className="sticky top-0 z-30 h-14 border-b border-slate-800/90 bg-[#070B14]/90 backdrop-blur-md px-4 lg:px-8 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              className="lg:hidden rounded-lg p-2 text-slate-300 hover:bg-slate-800"
              aria-label="Open navigation menu"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div className="flex items-center gap-2 text-xs text-slate-400 truncate">
              <span className="font-semibold text-slate-200 whitespace-nowrap">ISHARA</span>
              <span aria-hidden="true">/</span>
              <span className="text-indigo-300 font-medium truncate">{activeNavMeta.label}</span>
            </div>
          </div>

          <div className="flex items-center gap-3 shrink-0">
            {isAdminAuthenticated ? (
              <button
                type="button"
                onClick={handleSignOutAdmin}
                className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-3 py-1.5 text-xs font-medium text-emerald-300 hover:bg-emerald-500/20 transition-colors whitespace-nowrap"
              >
                <ShieldCheck className="h-3.5 w-3.5" />
                Admin Unlocked
              </button>
            ) : (
              <button
                type="button"
                onClick={() => setAdminModalOpen(true)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-[#0D1424] px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800 transition-colors whitespace-nowrap"
              >
                <KeyRound className="h-3.5 w-3.5 text-indigo-400" />
                Admin Access
              </button>
            )}
          </div>
        </header>

        <main className="flex-1 p-4 sm:p-6 lg:p-8 max-w-[1400px] w-full mx-auto">
          {activeTab === 'dashboard' && (
            <DashboardPage
              systemStatus={systemStatus}
              loading={loadingStatus}
              onNavigate={handleNavigate}
              onRefreshStatus={refreshSystemStatus}
            />
          )}
          {activeTab === 'live' && (
            <LiveRecognitionPage systemStatus={systemStatus} onRefreshStatus={refreshSystemStatus} />
          )}
          {activeTab === 'video' && (
            <RecordedVideoPage systemStatus={systemStatus} onRefreshStatus={refreshSystemStatus} />
          )}
          {activeTab === 'dataset' && (
            <DatasetCollectionPage
              systemStatus={systemStatus}
              isAdminAuthenticated={isAdminAuthenticated}
              onOpenAdminModal={() => setAdminModalOpen(true)}
              onRefreshStatus={refreshSystemStatus}
            />
          )}
          {activeTab === 'continuous' && (
            <ContinuousTranslationPage systemStatus={systemStatus} onNavigate={handleNavigate} />
          )}
          {activeTab === 'training' && (
            <ModelTrainingPage
              systemStatus={systemStatus}
              isAdminAuthenticated={isAdminAuthenticated}
              onOpenAdminModal={() => setAdminModalOpen(true)}
              onRefreshStatus={refreshSystemStatus}
            />
          )}
          {activeTab === 'learn' && <LearnIslPage />}
          {activeTab === 'history' && (
            <HistoryPage
              systemStatus={systemStatus}
              isAdminAuthenticated={isAdminAuthenticated}
              onOpenAdminModal={() => setAdminModalOpen(true)}
              onRefreshStatus={refreshSystemStatus}
            />
          )}
          {activeTab === 'settings' && (
            <SettingsPage
              systemStatus={systemStatus}
              loading={loadingStatus}
              isAdminAuthenticated={isAdminAuthenticated}
              onOpenAdminModal={() => setAdminModalOpen(true)}
              onSignOutAdmin={handleSignOutAdmin}
              onRefreshStatus={refreshSystemStatus}
            />
          )}
          {activeTab === 'about' && <AboutPage systemStatus={systemStatus} />}
        </main>

        <footer className="border-t border-slate-800/80 px-6 py-4 text-xs text-slate-500 flex flex-wrap items-center justify-between gap-2">
          <span>ISHARA · Breaking Communication Barriers Through AI</span>
          <span className="inline-flex items-center gap-1.5">
            <Activity className="h-3.5 w-3.5 text-indigo-400" />
            176-dim Multimodal Pipeline · English (en-IN) &amp; Kannada (kn-IN)
          </span>
        </footer>
      </div>

      <AdminAuthModal
        open={adminModalOpen}
        claimed={Boolean(systemStatus?.config.adminClaimed)}
        envConfigured={adminEnvConfigured}
        onClose={() => setAdminModalOpen(false)}
        onAuthenticated={() => {
          setIsAdminAuthenticated(true);
          refreshSystemStatus();
        }}
      />
    </div>
  );
}
