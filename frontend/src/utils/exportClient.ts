import type { Segment } from '../types';

export function downloadTextFile(content: string, filename: string, mimeType = 'text/plain;charset=utf-8') {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function formatSrtTime(seconds: number): string {
  const msTotal = Math.max(0, Math.round(seconds * 1000));
  const hrs = Math.floor(msTotal / 3600000);
  const mins = Math.floor((msTotal % 3600000) / 60000);
  const secs = Math.floor((msTotal % 60000) / 1000);
  const ms = msTotal % 1000;
  return `${String(hrs).padStart(2, '0')}:${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')},${String(ms).padStart(3, '0')}`;
}

export function buildSrtContent(text: string, segments: Segment[]): string {
  if (!segments.length) {
    return `1\n00:00:00,000 --> 00:00:05,000\n${text}\n`;
  }
  return segments
    .map(
      (s, idx) =>
        `${idx + 1}\n${formatSrtTime(s.start_time)} --> ${formatSrtTime(s.end_time)}\n${s.english_text}\n`
    )
    .join('\n');
}
