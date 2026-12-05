class PcmProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._chunkSize = 3200; // 200ms at 16kHz (within 100-250ms target)
    this._outBuffer = new Float32Array(this._chunkSize);
    this._outCount = 0;
    this._phase = 0.0;
    this._prevSample = 0.0;
    this._gain = 1.0;
    this._seq = 0;

    this.port.onmessage = (event) => {
      const msg = event.data;
      if (!msg || typeof msg !== 'object') return;
      if (msg.type === 'set_gain' && typeof msg.gain === 'number') {
        this._gain = Math.max(0.2, Math.min(3.0, msg.gain));
      } else if (msg.type === 'flush') {
        this._flushRemaining();
      }
    };
  }

  _emitChunk(floatSlice) {
    const pcm16 = new Int16Array(floatSlice.length);
    let peak = 0;
    let sumSq = 0;
    for (let i = 0; i < floatSlice.length; i++) {
      const s = Math.max(-1, Math.min(1, floatSlice[i] * this._gain));
      const absS = Math.abs(s);
      if (absS > peak) peak = absS;
      sumSq += s * s;
      pcm16[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    const rms = Math.sqrt(sumSq / Math.max(1, floatSlice.length));
    this._seq += 1;

    // 8-byte header: magic 0x4C56 ('LV'), flags=0, seq (uint32 LE) + PCM16 payload
    const packet = new ArrayBuffer(8 + pcm16.byteLength);
    const view = new DataView(packet);
    view.setUint16(0, 0x4c56, true);
    view.setUint16(2, 0, true);
    view.setUint32(4, this._seq, true);
    new Int16Array(packet, 8).set(pcm16);

    this.port.postMessage(
      {
        type: 'pcm_frame',
        buffer: packet,
        seq: this._seq,
        samples: floatSlice.length,
        rms,
        clipped: peak >= 0.99,
      },
      [packet]
    );
  }

  _flushRemaining() {
    if (this._outCount > 0) {
      const tail = this._outBuffer.slice(0, this._outCount);
      this._outCount = 0;
      this._emitChunk(tail);
    }
    this.port.postMessage({ type: 'flushed', lastSeq: this._seq });
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0 || !input[0]) {
      return true;
    }

    // Downmix to mono if multiple channels are present
    const ch0 = input[0];
    const chCount = input.length;
    const len = ch0.length;
    const step = sampleRate / 16000;

    // Stateful linear-interpolated + anti-aliased resampling preserving fractional phase across quanta
    let pos = this._phase;
    while (pos < len) {
      const idx = Math.floor(pos);
      const frac = pos - idx;
      let s0 = 0;
      let s1 = 0;
      if (chCount === 1) {
        s0 = idx === 0 ? this._prevSample : ch0[idx - 1];
        s1 = ch0[idx];
        // Simple 2-tap anti-aliasing + linear interpolation
        const interp = s0 + (s1 - s0) * frac;
        const smoothed = 0.5 * (interp + s1);
        this._outBuffer[this._outCount++] = smoothed;
      } else {
        for (let c = 0; c < chCount; c++) {
          s1 += input[c][idx];
          s0 += idx > 0 ? input[c][idx - 1] : input[c][0];
        }
        s0 /= chCount;
        s1 /= chCount;
        this._outBuffer[this._outCount++] = s0 + (s1 - s0) * frac;
      }

      if (this._outCount >= this._chunkSize) {
        this._emitChunk(this._outBuffer);
        this._outCount = 0;
      }
      pos += step;
    }

    this._phase = pos - len;
    if (len > 0) {
      this._prevSample = ch0[len - 1];
    }
    return true;
  }
}

registerProcessor('pcm-processor', PcmProcessor);
