import { describe, it, expect } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { App } from '../App';

describe('LinguaVoice AI Frontend', () => {
  it('renders the Dual-Panel Live Translator and switches display modes', () => {
    render(<App />);
    expect(screen.getByText(/LinguaVoice AI Live Translator/i)).toBeInTheDocument();
    expect(screen.getByText(/Auto-Detect: Enabled/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Start Recording/i })).toBeInTheDocument();

    // Dual-Panel default renders both panels
    expect(screen.getByRole('heading', { name: /Live Transcription/i })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: /English Translation/i })).toBeInTheDocument();

    // Switch to Transcription Only
    fireEvent.click(screen.getByRole('button', { name: /Transcription Only/i }));
    expect(screen.getByRole('heading', { name: /Live Transcription/i })).toBeInTheDocument();
    expect(screen.queryByRole('heading', { name: /English Translation/i })).not.toBeInTheDocument();

    // Switch to Translation Only
    fireEvent.click(screen.getByRole('button', { name: /Translation Only/i }));
    expect(screen.queryByRole('heading', { name: /Live Transcription/i })).not.toBeInTheDocument();
    expect(screen.getByRole('heading', { name: /English Translation/i })).toBeInTheDocument();

    // Switch back to Dual Panel
    fireEvent.click(screen.getByRole('button', { name: /Dual Panel/i }));
    expect(screen.getByRole('heading', { name: /Live Transcription/i })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: /English Translation/i })).toBeInTheDocument();
  });

  it('defaults to Local Offline Mode and enforces privacy consent before enabling Instant Browser Mic', () => {
    const mockCtor = function () {
      return {
        continuous: false,
        interimResults: false,
        lang: 'en-IN',
        maxAlternatives: 1,
        start: () => {},
        stop: () => {},
        abort: () => {},
        onstart: null,
        onresult: null,
        onerror: null,
        onend: null,
      };
    };
    (window as unknown as { SpeechRecognition?: unknown }).SpeechRecognition = mockCtor;

    render(<App />);
    expect(screen.getByRole('button', { name: /Local Offline Mode/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Instant Browser Mic \(Online\)/i })).toBeInTheDocument();
    expect(screen.getByText(/Source: Auto-Detect/i)).toBeInTheDocument();

    // Clicking Instant Browser Mic opens privacy warning modal
    fireEvent.click(screen.getByRole('button', { name: /Instant Browser Mic \(Online\)/i }));
    expect(screen.getByRole('dialog', { name: /Online Speech Recognition Privacy Warning/i })).toBeInTheDocument();

    // Accepting privacy switches to Online mode and shows Source Language selector
    fireEvent.click(screen.getByRole('button', { name: /I Understand, Enable Online Mode/i }));
    expect(screen.getByLabelText(/Online Source Language/i)).toBeInTheDocument();

    delete (window as unknown as { SpeechRecognition?: unknown }).SpeechRecognition;
  });

  it('navigates to Two-Person Conversation Mode and renders bidirectional controls', () => {
    render(<App />);
    fireEvent.click(screen.getByRole('link', { name: /Conversation Mode/i }));
    expect(screen.getByRole('heading', { name: /Two-Person Conversation Mode/i })).toBeInTheDocument();
    expect(screen.getByLabelText(/Person A Language/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/Person B Language/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/Performance Profile/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Reset Conversation/i })).toBeInTheDocument();
  });

  it('navigates to Model Modules and renders all four separate Whisper+NLLB modules', () => {
    render(<App />);
    fireEvent.click(screen.getByRole('link', { name: /Model Modules/i }));
    expect(screen.getByRole('heading', { name: /Dedicated Speech-to-English Modules/i })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: /Module 1: Whisper Tiny/i })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: /Module 2: Whisper Base/i })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: /Module 3: Whisper Small/i })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: /Module 4: Auto-Best/i })).toBeInTheDocument();
  });
});
