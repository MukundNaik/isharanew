export interface VoiceDiagnostics {
  supported: boolean;
  totalVoices: number;
  enInAvailable: boolean;
  knInAvailable: boolean;
  enInVoiceName: string | null;
  knInVoiceName: string | null;
}

class BilingualSpeechEngine {
  private currentRate = 1.0;
  private isPaused = false;
  private lastUtteranceText = '';
  private lastLang: 'en-IN' | 'kn-IN' = 'en-IN';

  public isSupported(): boolean {
    return typeof window !== 'undefined' && 'speechSynthesis' in window;
  }

  public getDiagnostics(): VoiceDiagnostics {
    if (!this.isSupported()) {
      return {
        supported: false,
        totalVoices: 0,
        enInAvailable: false,
        knInAvailable: false,
        enInVoiceName: null,
        knInVoiceName: null,
      };
    }

    const voices = window.speechSynthesis.getVoices();
    const enIn = voices.find((v) => v.lang.toLowerCase() === 'en-in') || voices.find((v) => v.lang.toLowerCase().startsWith('en'));
    const knIn = voices.find((v) => v.lang.toLowerCase() === 'kn-in') || voices.find((v) => v.lang.toLowerCase().startsWith('kn'));

    return {
      supported: true,
      totalVoices: voices.length,
      enInAvailable: Boolean(enIn),
      knInAvailable: Boolean(knIn),
      enInVoiceName: enIn ? `${enIn.name} (${enIn.lang})` : null,
      knInVoiceName: knIn ? `${knIn.name} (${knIn.lang})` : null,
    };
  }

  public speak(
    text: string,
    lang: 'en-IN' | 'kn-IN',
    options?: { rate?: number; onStart?: () => void; onEnd?: () => void; onError?: (err: string) => void }
  ): boolean {
    if (!this.isSupported() || !text.trim()) {
      options?.onError?.(!text.trim() ? 'No text available to speak.' : 'Web Speech API is not supported in this browser.');
      return false;
    }

    window.speechSynthesis.cancel();
    this.isPaused = false;
    this.lastUtteranceText = text;
    this.lastLang = lang;

    const rate = options?.rate ?? this.currentRate;
    this.currentRate = rate;

    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = lang;
    utterance.rate = Math.max(0.5, Math.min(1.6, rate));

    const voices = window.speechSynthesis.getVoices();
    const exactVoice = voices.find((v) => v.lang.toLowerCase() === lang.toLowerCase());
    const prefixVoice = voices.find((v) => v.lang.toLowerCase().startsWith(lang.slice(0, 2).toLowerCase()));
    if (exactVoice || prefixVoice) {
      utterance.voice = exactVoice || prefixVoice || null;
    }

    utterance.onstart = () => options?.onStart?.();
    utterance.onend = () => options?.onEnd?.();
    utterance.onerror = (ev) => options?.onError?.(ev.error || 'Speech synthesis error');

    window.speechSynthesis.speak(utterance);
    return true;
  }

  public pause(): void {
    if (this.isSupported() && window.speechSynthesis.speaking && !this.isPaused) {
      window.speechSynthesis.pause();
      this.isPaused = true;
    }
  }

  public resume(): void {
    if (this.isSupported() && this.isPaused) {
      window.speechSynthesis.resume();
      this.isPaused = false;
    }
  }

  public stop(): void {
    if (this.isSupported()) {
      window.speechSynthesis.cancel();
      this.isPaused = false;
    }
  }

  public repeat(options?: { rate?: number; onEnd?: () => void }): boolean {
    if (!this.lastUtteranceText) return false;
    return this.speak(this.lastUtteranceText, this.lastLang, options);
  }
}

export const speechEngine = new BilingualSpeechEngine();
