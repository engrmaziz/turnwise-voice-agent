// Wire codec, resampler, and playback queue. No DOM access, so Node can test it.

export const FRAME_MS = 20;
export const WIRE_RATE = 16000;
export const FRAME_SAMPLES = (WIRE_RATE * FRAME_MS) / 1000;

export const MSG = { HELLO: 0x01, PCM: 0x02, ACK: 0x03, CLOSE: 0x04, FLUSH: 0x05, INFO: 0x06 };

function withLength(type, bytes) {
  const out = new Uint8Array(5 + bytes.length);
  out[0] = type;
  new DataView(out.buffer).setUint32(1, bytes.length, true);
  out.set(bytes, 5);
  return out;
}

export function encodeHello(hello) {
  return withLength(MSG.HELLO, new TextEncoder().encode(JSON.stringify(hello)));
}

export function encodeAck(index, stream = "play") {
  const json = JSON.stringify({ stream, frame_index: index });
  return withLength(MSG.ACK, new TextEncoder().encode(json));
}

export function encodePcm(index, int16) {
  const out = new Uint8Array(5 + int16.byteLength);
  out[0] = MSG.PCM;
  new DataView(out.buffer).setUint32(1, index, true);
  out.set(new Uint8Array(int16.buffer, int16.byteOffset, int16.byteLength), 5);
  return out;
}

export function encodeClose() {
  return new Uint8Array([MSG.CLOSE]);
}

// Returns {type, index, pcm} | {type, index} | {type, info} | null for anything unknown.
export function decodeServerMessage(arrayBuffer) {
  const data = new Uint8Array(arrayBuffer);
  if (data.length < 5) return null;
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const type = data[0];
  const word = view.getUint32(1, true);
  if (type === MSG.PCM) {
    // The payload starts at byte 5. Int16Array needs an even offset, so copy the
    // bytes instead of viewing them in place.
    const body = data.slice(5, 5 + Math.floor((data.length - 5) / 2) * 2);
    return { type, index: word, pcm: new Int16Array(body.buffer) };
  }
  if (type === MSG.FLUSH) return { type, index: word };
  if (type === MSG.INFO) {
    if (word !== data.length - 5) return null;
    return { type, info: JSON.parse(new TextDecoder().decode(data.subarray(5))) };
  }
  return null;
}

export function floatToPcm16(floats) {
  const out = new Int16Array(floats.length);
  for (let i = 0; i < floats.length; i += 1) {
    const s = Math.max(-1, Math.min(1, floats[i]));
    out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  return out;
}

// Streaming windowed-sinc resampler. State carries across calls, so worklet
// blocks of 128 samples neither drop samples nor click at the block edges, and
// the low-pass keeps energy above 8 kHz from folding into the speech band.
export class Resampler {
  constructor(srcRate, dstRate = WIRE_RATE) {
    this.step = srcRate / dstRate;
    this.cutoff = Math.min(1, dstRate / srcRate) * 0.92;
    this.half = Math.ceil(8 / this.cutoff);
    this.history = new Float32Array(this.half);
    this.position = this.half;
  }

  push(input) {
    if (this.step === 1) return input;
    const buffer = new Float32Array(this.history.length + input.length);
    buffer.set(this.history, 0);
    buffer.set(input, this.history.length);
    const out = [];
    while (this.position + this.half < buffer.length) {
      out.push(this._sample(buffer, this.position));
      this.position += this.step;
    }
    const keepFrom = Math.max(0, Math.floor(this.position) - this.half);
    this.history = buffer.slice(keepFrom);
    this.position -= keepFrom;
    return Float32Array.from(out);
  }

  _sample(buffer, position) {
    const center = Math.floor(position);
    let acc = 0;
    let norm = 0;
    for (let i = center - this.half + 1; i <= center + this.half; i += 1) {
      const x = position - i;
      const window = 0.5 + 0.5 * Math.cos((Math.PI * x) / this.half);
      const angle = Math.PI * x * this.cutoff;
      const weight = (Math.abs(angle) < 1e-9 ? 1 : Math.sin(angle) / angle) * window;
      acc += buffer[i] * weight;
      norm += weight;
    }
    return norm === 0 ? 0 : acc / norm;
  }
}

// Cuts a float stream into numbered 20 ms PCM16 frames. One instance per call,
// because the server rejects a frame index that does not start again at 0.
export class Framer {
  constructor() {
    this.pending = new Float32Array(0);
    this.index = 0;
  }

  push(samples, emit) {
    const joined = new Float32Array(this.pending.length + samples.length);
    joined.set(this.pending, 0);
    joined.set(samples, this.pending.length);
    let offset = 0;
    while (joined.length - offset >= FRAME_SAMPLES) {
      emit(this.index, floatToPcm16(joined.subarray(offset, offset + FRAME_SAMPLES)));
      this.index += 1;
      offset += FRAME_SAMPLES;
    }
    this.pending = joined.slice(offset);
  }
}

// Schedules agent audio back to back. A frame is acked when it starts to play,
// not when it arrives, so the server knows what the caller has actually heard.
export class Player {
  constructor(ctx, onPlayed, timers = globalThis) {
    this.ctx = ctx;
    this.onPlayed = onPlayed;
    this.timers = timers;
    this.playTime = 0;
    this.active = new Map();
  }

  enqueue(index, pcm) {
    if (pcm.length === 0) return;
    const buffer = this.ctx.createBuffer(1, pcm.length, WIRE_RATE);
    const channel = buffer.getChannelData(0);
    for (let i = 0; i < pcm.length; i += 1) channel[i] = pcm[i] / 32768;
    const source = this.ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(this.ctx.destination);
    const startAt = Math.max(this.playTime, this.ctx.currentTime);
    source.start(startAt);
    this.playTime = startAt + buffer.duration;
    const waitMs = Math.max(0, (startAt - this.ctx.currentTime) * 1000);
    const timer = this.timers.setTimeout(() => this.onPlayed(index), waitMs);
    this.active.set(index, { source, timer });
    source.onended = () => this.active.delete(index);
  }

  // Barge-in: drop everything that has not finished playing.
  flush() {
    for (const { source, timer } of this.active.values()) {
      this.timers.clearTimeout(timer);
      source.onended = null;
      try {
        source.stop();
      } catch {
        // stop() throws only when the source never started; nothing to silence then.
      }
    }
    this.active.clear();
    this.playTime = 0;
  }
}
