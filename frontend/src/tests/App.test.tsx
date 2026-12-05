import { describe, it, expect } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { App } from '../App';

describe('LinguaVoice AI Frontend', () => {
  it('renders the Dual-Panel Dashboard and switches display modes', () => {
    render(<App />);
    expect(screen.getByText(/LinguaVoice AI Dashboard/i)).toBeInTheDocument();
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
});
