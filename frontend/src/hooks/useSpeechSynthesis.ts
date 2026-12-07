import { useCallback, useEffect, useRef, useState } from 'react';
import type { ConversationLang } from '../types';

const LANG_TO_BCP47: Record<ConversationLang, string> = {
  en: 'en-IN',
  ta: 'ta-IN',
  te: 'te-IN',
  ml: 'ml-IN',
  kn: 'kn-IN',
  hi: 'hi-IN',
};

export interface TtsVoiceInfo {
  voiceURI: string;
  name: string;
  lang: string;
}

export function useSpeechSynthesis(options?: {
  onSpeakingChange?: (speaking: boolean) => void;
}) {
  const isSupported = typeof window !== 'undefined' && 'speechSynthesis' in window;
  const [voices, setVoices] = useState<TtsVoiceInfo[]>([]);
  const [selectedVoiceURI, setSelectedVoiceURI] = useState<string>('auto');
  const [rate, setRate] = useState<number>(1.0);
  const [volume, setVolume] = useState<number>(1.0);
  const [isSpeaking, setIsSpeaking] = useState<boolean>(false);
  const [lastTtsMs, setLastTtsMs] = useState<number | null>(null);

  const queueRef = useRef<Array<{ text: string; lang: ConversationLang }>>([]);
  const speakingRef = useRef<boolean>(false);
  const onSpeakingChangeRef = useRef(options?.onSpeakingChange);
  onSpeakingChangeRef.current = options?.onSpeakingChange;

  useEffect(() => {
    if (!isSupported) return;
    const loadVoices = () => {
      const list = window.speechSynthesis.getVoices().map((v) => ({
        voiceURI: v.voiceURI,
        name: v.name,
        lang: v.lang,
      }));
      setVoices(list);
    };
    loadVoices();
    window.speechSynthesis.addEventListener?.('voiceschanged', loadVoices);
    return () => {
      window.speechSynthesis.removeEventListener?.('voiceschanged', loadVoices);
    };
  }, [isSupported]);

  const setSpeakingState = useCallback((val: boolean) => {
    speakingRef.current = val;
    setIsSpeaking(val);
    onSpeakingChangeRef.current?.(val);
  }, []);

  const hasVoiceForLang = useCallback(
    (lang: ConversationLang): boolean => {
      const prefix = lang.toLowerCase();
      return voices.some((v) => v.lang.toLowerCase().startsWith(prefix));
    },
    [voices]
  );

  const playNext = useCallback(() => {
    if (!isSupported) return;
    if (speakingRef.current || queueRef.current.length === 0) return;

    const item = queueRef.current.shift()!;
    const utter = new SpeechSynthesisUtterance(item.text);
    const bcp = LANG_TO_BCP47[item.lang] || 'en-US';
    utter.lang = bcp;
    utter.rate = rate;
    utter.volume = volume;

    const allVoices = window.speechSynthesis.getVoices();
    if (selectedVoiceURI !== 'auto') {
      const chosen = allVoices.find((v) => v.voiceURI === selectedVoiceURI);
      if (chosen) utter.voice = chosen;
    } else {
      const matched =
        allVoices.find((v) => v.lang.toLowerCase() === bcp.toLowerCase()) ||
        allVoices.find((v) => v.lang.toLowerCase().startsWith(item.lang.toLowerCase()));
      if (matched) utter.voice = matched;
    }

    const t0 = performance.now();
    setSpeakingState(true);

    utter.onstart = () => {
      setLastTtsMs(Math.round(performance.now() - t0));
    };
    utter.onend = () => {
      setSpeakingState(false);
      playNext();
    };
    utter.onerror = () => {
      setSpeakingState(false);
      playNext();
    };

    window.speechSynthesis.speak(utter);
  }, [isSupported, rate, selectedVoiceURI, setSpeakingState, volume]);

  const enqueueSpeak = useCallback(
    (text: string, lang: ConversationLang) => {
      const cleaned = text.trim();
      if (!isSupported || !cleaned) return;
      queueRef.current.push({ text: cleaned, lang });
      playNext();
    },
    [isSupported, playNext]
  );

  const cancelSpeech = useCallback(() => {
    queueRef.current = [];
    if (isSupported) {
      window.speechSynthesis.cancel();
    }
    setSpeakingState(false);
  }, [isSupported, setSpeakingState]);

  const speakNow = useCallback(
    (text: string, lang: ConversationLang) => {
      cancelSpeech();
      enqueueSpeak(text, lang);
    },
    [cancelSpeech, enqueueSpeak]
  );

  useEffect(() => {
    return () => {
      if (isSupported) {
        window.speechSynthesis.cancel();
      }
    };
  }, [isSupported]);

  return {
    isSupported,
    voices,
    selectedVoiceURI,
    setSelectedVoiceURI,
    rate,
    setRate,
    volume,
    setVolume,
    isSpeaking,
    lastTtsMs,
    hasVoiceForLang,
    enqueueSpeak,
    speakNow,
    cancelSpeech,
  };
}
