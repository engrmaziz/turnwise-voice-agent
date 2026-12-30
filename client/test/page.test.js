// The page itself, main.js included, against a server played by the test.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { test } from "node:test";
import { setTimeout as sleep } from "node:timers/promises";

import { Microphone, openPage } from "../../evals/page/browser.mjs";
import { FRAME_SAMPLES, MSG, encodePcm } from "../audio.js";

const client = new URL("../", import.meta.url);
const load = (path) => readFile(new URL(path === "/" ? "index.html" : path.slice(1), client), "utf8");

class FakeSocket {
  static OPEN = 1;
  static all = [];
  constructor(url) {
    this.url = url;
    this.readyState = 0;
    this.sent = [];
    FakeSocket.all.push(this);
    setImmediate(() => {
      this.readyState = 1;
      this.onopen();
    });
  }
  send(bytes) {
    assert.equal(this.readyState, 1, "sent on a socket that is not open");
    this.sent.push(Uint8Array.from(bytes));
  }
  // The server's half of the closing handshake arrives later.
  close() {
    this.readyState = 2;
  }
  closed(code) {
    this.readyState = 3;
    this.onclose({ code });
  }
  receive(bytes) {
    this.onmessage({ data: Uint8Array.from(bytes).buffer });
  }
  info(info) {
    const json = new TextEncoder().encode(JSON.stringify(info));
    this.receive([MSG.INFO, json.length, 0, 0, 0, ...json]);
  }
  of(type) {
    return this.sent.filter((bytes) => bytes[0] === type);
  }
}

async function until(done, what) {
  for (let waited = 0; waited < 2000; waited += 5) {
    if (done()) return;
    await sleep(5);
  }
  assert.fail(`never happened: ${what}`);
}

async function connect({ rate = 48000, echoCancellation = true } = {}) {
  FakeSocket.all = [];
  const microphone = new Microphone(rate, { echoCancellation });
  const page = await openPage({ load, microphone, WebSocket: FakeSocket, host: "clinic", token: " key " });
  await press(page);
  return { page, microphone, socket: FakeSocket.all[0] };
}

async function press(page) {
  assert.ok(page.get("start").click());
  await until(() => !page.get("stop").disabled, "the call connects");
}

function heard(socket) {
  const samples = [];
  for (const bytes of socket.of(MSG.PCM)) {
    samples.push(...new Int16Array(bytes.slice(5).buffer));
  }
  return samples;
}

for (const rate of [44100, 48000]) {
  test(`a ${rate} Hz microphone reaches the socket as numbered 16 kHz frames`, async () => {
    const { page, microphone, socket } = await connect({ rate });
    const tone = Float32Array.from({ length: rate / 2 }, (_, i) =>
      0.5 * Math.sin((2 * Math.PI * 500 * i) / rate)
    );
    microphone.say(tone);
    await until(() => !microphone.speaking && socket.of(MSG.PCM).length > 30, "the tone is sent");
    page.get("stop").click();

    assert.equal(socket.url, "ws://clinic/v1/audio");
    const hello = JSON.parse(new TextDecoder().decode(socket.sent[0].subarray(5)));
    assert.equal(hello.sample_rate_hz, 16000);
    assert.equal(hello.token, "key");
    assert.equal(hello.aec, true);
    const frames = socket.of(MSG.PCM);
    frames.forEach((bytes, i) => {
      assert.equal(bytes.length, 5 + FRAME_SAMPLES * 2);
      assert.equal(new DataView(bytes.buffer).getUint32(1, true), i);
    });
    // 500 Hz for half a second crosses zero 500 times, whatever the microphone's rate.
    const loud = heard(socket);
    const first = loud.findIndex((s) => Math.abs(s) > 1000);
    const last = loud.findLastIndex((s) => Math.abs(s) > 1000);
    assert.ok(Math.abs(last - first - 8000) < 80, `${last - first} samples of tone`);
    let crossings = 0;
    for (let i = first; i < last; i += 1) crossings += loud[i] < 0 !== loud[i + 1] < 0;
    assert.ok(Math.abs(crossings - 500) <= 4, `${crossings} crossings`);
  });
}

test("a flush silences the page at once and no later frame is acked", async () => {
  const { page, socket } = await connect();
  const [ctx] = page.contexts;
  for (let i = 0; i < 50; i += 1) socket.receive(encodePcm(i, new Int16Array(FRAME_SAMPLES)));
  assert.ok(ctx.remaining > 0.9);
  await until(() => socket.of(MSG.ACK).length >= 3, "the first frames play");
  socket.receive([MSG.FLUSH, 50, 0, 0, 0]);
  assert.equal(ctx.remaining, 0);
  const acked = socket.of(MSG.ACK).length;
  assert.ok(acked < 50);
  await sleep(100);
  assert.equal(socket.of(MSG.ACK).length, acked);
  socket.receive(encodePcm(50, new Int16Array(FRAME_SAMPLES)));
  await until(() => socket.of(MSG.ACK).length === acked + 1, "the next reply plays");
  page.get("stop").click();
});

test("captions and state are shown", async () => {
  const { page, socket } = await connect();
  socket.info({ kind: "caption", who: "agent", text: "How can I help you?" });
  socket.info({ kind: "caption", who: "caller", text: "Hello" });
  socket.info({ kind: "state", state: "GREET" });
  assert.deepEqual(page.lines(), [
    { who: "agent", text: "How can I help you?" },
    { who: "caller", text: "Hello" },
  ]);
  assert.equal(page.get("state").textContent, "GREET");
  page.get("stop").click();
});

test("hanging up releases the microphone, stops the sound, and tells the server", async () => {
  const { page, microphone, socket } = await connect();
  for (let i = 0; i < 50; i += 1) socket.receive(encodePcm(i, new Int16Array(FRAME_SAMPLES)));
  page.get("stop").click();
  assert.deepEqual([...socket.sent.at(-1)], [MSG.CLOSE]);
  assert.ok(microphone.tracks[0].stopped);
  assert.equal(page.contexts[0].state, "closed");
  assert.equal(page.get("status").textContent, "Call ended.");
  assert.ok(page.get("stop").disabled && !page.get("start").disabled);
});

test("the old call's late goodbye does not hang up the new call", async () => {
  const { page, microphone, socket } = await connect();
  page.get("stop").click();
  await press(page);
  socket.closed(1000);
  assert.equal(page.contexts[1].state, "running");
  assert.equal(microphone.tracks[1].stopped, false);
  assert.match(page.get("status").textContent, /^Connected/);
  assert.equal(page.get("stop").disabled, false);
  page.get("stop").click();
});

for (const [code, status] of [
  [1000, "Call ended."],
  [1013, "All lines are busy. Please try again soon."],
  [1006, "Connection lost (1006)."],
]) {
  test(`the server closing with ${code} ends the call on the page`, async () => {
    const { page, microphone, socket } = await connect();
    socket.closed(code);
    assert.equal(page.get("status").textContent, status);
    assert.ok(microphone.tracks[0].stopped);
    assert.equal(page.contexts[0].state, "closed");
    assert.ok(page.get("stop").disabled && !page.get("start").disabled);
  });
}

test("without echo cancellation the server is told, and so is the caller", async () => {
  const { page, socket } = await connect({ echoCancellation: false });
  assert.equal(JSON.parse(new TextDecoder().decode(socket.sent[0].subarray(5))).aec, false);
  assert.match(page.get("status").textContent, /Wear headphones/);
  page.get("stop").click();
});
