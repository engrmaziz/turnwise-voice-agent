import assert from "node:assert/strict";
import { test } from "node:test";

import {
  FRAME_SAMPLES,
  Framer,
  MSG,
  Player,
  Resampler,
  decodeServerMessage,
  encodeAck,
  encodeHello,
  encodePcm,
} from "../audio.js";

function rms(samples) {
  let acc = 0;
  for (const s of samples) acc += s * s;
  return Math.sqrt(acc / samples.length);
}

function tone(hz, rate, seconds) {
  const out = new Float32Array(rate * seconds);
  for (let i = 0; i < out.length; i += 1) out[i] = Math.sin((2 * Math.PI * hz * i) / rate);
  return out;
}

function resampleInBlocks(samples, rate) {
  const resampler = new Resampler(rate);
  const parts = [];
  for (let i = 0; i < samples.length; i += 128) {
    parts.push(...resampler.push(samples.subarray(i, i + 128)));
  }
  return parts;
}

class FakeContext {
  constructor() {
    this.currentTime = 0;
    this.destination = {};
    this.sources = [];
  }
  createBuffer(_channels, length, rate) {
    const data = new Float32Array(length);
    return { duration: length / rate, getChannelData: () => data };
  }
  createBufferSource() {
    const source = {
      connect() {},
      start(at) {
        source.startedAt = at;
      },
      stop() {
        source.stopped = true;
      },
    };
    this.sources.push(source);
    return source;
  }
}

class FakeTimers {
  constructor() {
    this.pending = new Map();
    this.next = 1;
  }
  setTimeout(fn, ms) {
    this.pending.set(this.next, { fn, ms });
    return this.next++;
  }
  clearTimeout(id) {
    this.pending.delete(id);
  }
  runUpTo(ms) {
    for (const [id, item] of [...this.pending]) {
      if (item.ms <= ms) {
        this.pending.delete(id);
        item.fn();
      }
    }
  }
}

test("a server PCM frame decodes although its payload starts at an odd byte", () => {
  const pcm = Int16Array.from({ length: FRAME_SAMPLES }, (_, i) => i - 160);
  const wire = encodePcm(7, pcm);
  const message = decodeServerMessage(wire.buffer);
  assert.equal(message.type, MSG.PCM);
  assert.equal(message.index, 7);
  assert.deepEqual(message.pcm, pcm);
});

test("flush, info, and unknown messages", () => {
  const flush = Uint8Array.from([MSG.FLUSH, 9, 0, 0, 0]);
  assert.deepEqual(decodeServerMessage(flush.buffer), { type: MSG.FLUSH, index: 9 });
  const info = encodeHello({ kind: "state", state: "CONFIRM" });
  info[0] = MSG.INFO;
  assert.deepEqual(decodeServerMessage(info.buffer).info, { kind: "state", state: "CONFIRM" });
  assert.equal(decodeServerMessage(Uint8Array.from([0x7f, 0, 0, 0, 0]).buffer), null);
  assert.equal(decodeServerMessage(new ArrayBuffer(2)), null);
});

test("acks name the play stream", () => {
  const body = new TextDecoder().decode(encodeAck(3).subarray(5));
  assert.deepEqual(JSON.parse(body), { stream: "play", frame_index: 3 });
});

for (const rate of [44100, 48000]) {
  test(`resampling ${rate} Hz keeps the rate, the voice band, and rejects aliases`, () => {
    const voice = resampleInBlocks(tone(440, rate, 1), rate);
    assert.ok(Math.abs(voice.length - 16000) < 20, `got ${voice.length} samples`);
    assert.ok(Math.abs(rms(voice.slice(100, -100)) - Math.SQRT1_2) < 0.01);
    const hiss = resampleInBlocks(tone(12000, rate, 1), rate);
    assert.ok(rms(hiss.slice(100, -100)) < 0.02, "12 kHz must not fold into the speech band");
  });
}

test("a new framer starts at frame 0 for the second call", () => {
  const seen = [];
  const emit = (index, pcm) => seen.push([index, pcm.length]);
  new Framer().push(new Float32Array(FRAME_SAMPLES * 2 + 5), emit);
  new Framer().push(new Float32Array(FRAME_SAMPLES), emit);
  assert.deepEqual(seen, [
    [0, FRAME_SAMPLES],
    [1, FRAME_SAMPLES],
    [0, FRAME_SAMPLES],
  ]);
});

test("frames are acked when they play and a flush silences the rest", () => {
  const ctx = new FakeContext();
  const timers = new FakeTimers();
  const acked = [];
  const player = new Player(ctx, (index) => acked.push(index), timers);
  for (let i = 0; i < 5; i += 1) player.enqueue(i, new Int16Array(FRAME_SAMPLES));
  assert.deepEqual(ctx.sources.map((s) => Math.round(s.startedAt * 1000)), [0, 20, 40, 60, 80]);
  timers.runUpTo(40);
  assert.deepEqual(acked, [0, 1, 2]);
  player.flush();
  timers.runUpTo(1000);
  assert.deepEqual(acked, [0, 1, 2]);
  assert.ok(ctx.sources.every((s) => s.stopped));
});
