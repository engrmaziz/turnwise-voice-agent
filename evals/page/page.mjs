// One call page in its own process. The caller is run.py: it writes JSON lines
// here to speak or press a button, and reads back what the page shows and plays.
//
//   node evals/page/page.mjs '{"host":"127.0.0.1:8000","token":"…","rate":48000,"aec":true}'

import { readFileSync } from "node:fs";
import { createInterface } from "node:readline";

import { MSG, decodeServerMessage } from "../../client/audio.js";
import { Microphone, openPage } from "./browser.mjs";

const { host, token, rate, aec } = JSON.parse(process.argv[2]);
const emit = (event, fields = {}) =>
  console.log(JSON.stringify({ event, at_ms: Math.round(performance.now()), ...fields }));

async function load(path) {
  const answer = await fetch(`http://${host}${path}`);
  if (!answer.ok) throw new Error(`${path} answered ${answer.status}`);
  return answer.text();
}

// 16-bit mono at the microphone's own rate, as written by run.py.
function readPcm(path) {
  const bytes = readFileSync(path);
  const pcm = new Int16Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length));
  return Float32Array.from(pcm, (sample) => sample / 32768);
}

const wire = { frames: 0, acks: 0 };
let page = null;
const player = () => page.contexts.at(-1);

// Node's own WebSocket, watched. The page's handler runs between the two looks.
class WatchedSocket extends WebSocket {
  constructor(url) {
    super(url);
    this.addEventListener("message", ({ data }) => {
      if (decodeServerMessage(data)?.type !== MSG.FLUSH) return;
      const queued_ms = Math.round(player().remaining * 1000);
      const speech_ms = microphone.speaking ? Math.round(performance.now() - microphone.beganAt) : null;
      setImmediate(() => {
        emit("flush", { queued_ms, speech_ms, left_ms: Math.round(player().remaining * 1000) });
      });
    });
    this.addEventListener("close", ({ code }) => {
      const cut_ms = Math.round(player().remaining * 1000);
      setImmediate(() => emit("close", { code, cut_ms, ...wire }));
    });
  }
  send(bytes) {
    if (bytes[0] === MSG.PCM) wire.frames += 1;
    if (bytes[0] === MSG.ACK) wire.acks += 1;
    super.send(bytes);
  }
}

const microphone = new Microphone(rate, { echoCancellation: aec });
page = await openPage({
  load,
  microphone,
  WebSocket: WatchedSocket,
  host,
  token,
  changed(element) {
    if (element.id === "status") emit("status", { text: element.textContent });
    if (element.id === "state") emit("state", { text: element.textContent });
    if (element.id === "transcript") emit("line", page.lines().at(-1));
  },
});

const seen = { playing: false, speaking: false };
const watch = setInterval(() => {
  const playing = Boolean(player()?.audible);
  if (playing !== seen.playing) emit("playing", { on: (seen.playing = playing) });
  if (microphone.speaking !== seen.speaking) {
    emit("speaking", { on: (seen.speaking = microphone.speaking) });
  }
}, 10);

for await (const line of createInterface({ input: process.stdin })) {
  const command = JSON.parse(line);
  if (command.do === "say") microphone.say(readPcm(command.path));
  if (command.do === "press") emit("pressed", { id: command.id, took: page.get(command.id).click() });
  if (command.do === "look") {
    emit("look", {
      tracks_open: microphone.tracks.filter((track) => !track.stopped).length,
      contexts_open: page.contexts.filter((ctx) => ctx.state !== "closed").length,
      sound_ms: Math.round((player()?.remaining ?? 0) * 1000),
      start: !page.get("start").disabled,
      stop: !page.get("stop").disabled,
      ...wire,
    });
  }
  if (command.do === "leave") break;
}
clearInterval(watch);
process.exit(0);
