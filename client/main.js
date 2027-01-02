import {
  FRAME_SAMPLES,
  Framer,
  MSG,
  Player,
  Resampler,
  WIRE_RATE,
  decodeServerMessage,
  encodeAck,
  encodeClose,
  encodeHello,
  encodePcm,
} from "/audio.js";

const WS_PATH = "/v1/audio";
const CLOSE_REASONS = {
  1000: "Call ended.",
  1003: "The server rejected a message.",
  1008: "Access denied. Check the access token.",
  1011: "The server could not keep up. Please call again.",
  1013: "All lines are busy. Please try again soon.",
};

const $ = (id) => document.getElementById(id);
let call = null;

function setStatus(text) {
  $("status").textContent = text;
}

function addLine(who, text) {
  const row = document.createElement("li");
  row.className = who;
  const label = document.createElement("b");
  label.textContent = who === "agent" ? "Turnwise" : "You";
  row.append(label, document.createTextNode(" " + text));
  $("transcript").append(row);
  row.scrollIntoView({ block: "nearest" });
}

function onInfo(info) {
  if (info.kind === "caption") addLine(info.who, info.text);
  if (info.kind === "state") $("state").textContent = info.state;
}

async function start() {
  $("start").disabled = true;
  $("transcript").replaceChildren();
  setStatus("Asking for the microphone…");
  const media = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, channelCount: 1 },
  });
  const settings = media.getAudioTracks()[0].getSettings();
  const ctx = new AudioContext();
  call = { media, ctx, socket: null };
  await ctx.audioWorklet.addModule("/capture-worklet.js");

  const scheme = location.protocol === "https:" ? "wss" : "ws";
  const socket = new WebSocket(`${scheme}://${location.host}${WS_PATH}`);
  call.socket = socket;
  socket.binaryType = "arraybuffer";
  const player = new Player(ctx, (index) => {
    if (socket.readyState === WebSocket.OPEN) socket.send(encodeAck(index));
  });
  socket.onmessage = (event) => {
    const message = decodeServerMessage(event.data);
    if (message === null) return;
    if (message.type === MSG.PCM) player.enqueue(message.index, message.pcm);
    if (message.type === MSG.FLUSH) player.flush();
    if (message.type === MSG.INFO) onInfo(message.info);
  };
  socket.onclose = (event) => {
    player.flush();
    // A call that was hung up closes late. By then the next one may be open.
    if (call === null || call.socket !== socket) return;
    cleanup(CLOSE_REASONS[event.code] || `Connection lost (${event.code}).`);
  };
  await new Promise((resolve, reject) => {
    socket.onopen = resolve;
    socket.onerror = () => reject(new Error("Could not reach the server."));
  });
  socket.send(
    encodeHello({
      session_id: crypto.randomUUID(),
      sample_rate_hz: WIRE_RATE,
      frame_samples: FRAME_SAMPLES,
      aec: Boolean(settings.echoCancellation),
      ns: Boolean(settings.noiseSuppression),
      token: $("token").value.trim(),
    })
  );

  const resampler = new Resampler(ctx.sampleRate);
  const framer = new Framer();
  const capture = new AudioWorkletNode(ctx, "capture");
  capture.port.onmessage = (event) => {
    if (socket.readyState !== WebSocket.OPEN) return;
    framer.push(resampler.push(event.data), (index, pcm) => socket.send(encodePcm(index, pcm)));
  };
  const mute = ctx.createGain();
  mute.gain.value = 0;
  ctx.createMediaStreamSource(media).connect(capture).connect(mute).connect(ctx.destination);
  $("stop").disabled = false;
  setStatus(
    settings.echoCancellation
      ? "Connected. Speak when you are ready; you can interrupt."
      : "Connected without echo cancellation. Wear headphones; interrupting is off."
  );
}

function cleanup(message) {
  if (call === null) return;
  const { media, ctx, socket } = call;
  call = null;
  media.getTracks().forEach((track) => track.stop());
  ctx.close();
  if (socket && socket.readyState === WebSocket.OPEN) {
    socket.send(encodeClose());
    socket.close();
  }
  $("start").disabled = false;
  $("stop").disabled = true;
  setStatus(message);
}

$("start").addEventListener("click", () => {
  start().catch((error) => {
    cleanup("");
    $("start").disabled = false;
    setStatus(`Could not start the call: ${error.message}`);
  });
});
$("stop").addEventListener("click", () => cleanup("Call ended."));
