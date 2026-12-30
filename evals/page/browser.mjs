// Stand-ins for the parts of a browser the call page touches, so that its own
// main.js, audio.js, and capture-worklet.js run in Node. The audio clock runs in
// real time. There is no echo: the microphone never hears what the page plays.

import vm from "node:vm";

const BLOCK = 128;
const TICK_MS = 5;
// A real microphone is never digitally silent.
const FLOOR = 12 / 32768;

export class Element {
  constructor(id, changed = () => {}) {
    this.id = id;
    this.changed = changed;
    this.className = "";
    this.disabled = false;
    this.value = "";
    this.children = [];
    this.listeners = new Map();
    this.text = "";
  }
  get textContent() {
    return this.children.length ? this.children.map((c) => c.textContent).join("") : this.text;
  }
  set textContent(text) {
    this.children = [];
    this.text = text;
    this.changed(this);
  }
  append(...nodes) {
    this.children.push(...nodes);
    this.changed(this);
  }
  replaceChildren(...nodes) {
    this.children = nodes;
    this.text = "";
  }
  scrollIntoView() {}
  addEventListener(type, listener) {
    this.listeners.set(type, [...(this.listeners.get(type) ?? []), listener]);
  }
  // A disabled button does nothing, as in a browser.
  click() {
    if (this.disabled) return false;
    for (const listener of this.listeners.get("click") ?? []) listener({ target: this });
    return true;
  }
}

function parsePage(html, changed) {
  const elements = new Map();
  for (const [, attributes] of html.matchAll(/<\w+\s([^>]*)>/g)) {
    const id = /\bid="([^"]+)"/.exec(attributes);
    if (!id) continue;
    const element = new Element(id[1], changed);
    element.disabled = /\bdisabled\b/.test(attributes);
    element.text = new RegExp(`id="${id[1]}"[^>]*>([^<]*)<`).exec(html)?.[1] ?? "";
    elements.set(id[1], element);
  }
  return elements;
}

export class Microphone {
  constructor(rate, { echoCancellation = true } = {}) {
    this.rate = rate;
    this.settings = { echoCancellation, noiseSuppression: true, sampleRate: rate };
    this.queue = [];
    this.offset = 0;
    this.tracks = [];
    this.beganAt = 0;
    this.endedAt = 0;
  }
  say(samples) {
    if (samples.length) this.queue.push(samples);
  }
  get speaking() {
    return this.queue.length > 0;
  }
  open() {
    const track = {
      stopped: false,
      getSettings: () => this.settings,
      stop: () => {
        track.stopped = true;
      },
    };
    this.tracks.push(track);
    return { getAudioTracks: () => [track], getTracks: () => [track], microphone: this };
  }
  read(block) {
    for (let i = 0; i < block.length; i += 1) {
      block[i] = (Math.random() * 2 - 1) * FLOOR * 1.7;
      const samples = this.queue[0];
      if (!samples) continue;
      if (this.offset === 0) this.beganAt = performance.now();
      block[i] += samples[this.offset];
      this.offset += 1;
      if (this.offset === samples.length) {
        this.queue.shift();
        this.offset = 0;
        this.endedAt = performance.now();
      }
    }
  }
}

class Node {
  constructor(ctx) {
    this.ctx = ctx;
    this.outputs = [];
  }
  connect(node) {
    this.outputs.push(node);
    return node;
  }
  reaches(node) {
    return this === node || this.outputs.some((next) => next.reaches(node));
  }
}

function audioClasses(page) {
  let portForNew = null;
  class AudioWorkletProcessor {
    constructor() {
      this.port = portForNew;
    }
  }

  class AudioContext {
    constructor() {
      this.sampleRate = page.rate;
      this.state = "running";
      this.destination = new Node(this);
      this.processors = new Map();
      this.microphones = [];
      this.worklets = [];
      // Every sound the page scheduled: {from, until, stopped} on this clock.
      this.sources = [];
      this.live = new Set();
      this.blocks = 0;
      this.input = new Float32Array(BLOCK);
      this.startedAt = performance.now();
      this.audioWorklet = { addModule: (path) => this._addModule(path) };
      this.timer = setInterval(() => this._render(), TICK_MS);
      page.contexts.push(this);
    }
    get currentTime() {
      return (this.blocks * BLOCK) / this.sampleRate;
    }
    async _addModule(path) {
      const registerProcessor = (name, type) => this.processors.set(name, type);
      const scope = vm.createContext({ AudioWorkletProcessor, registerProcessor, Float32Array });
      vm.runInContext(await page.load(path), scope, { filename: path });
    }
    _render() {
      const due = ((performance.now() - this.startedAt) / 1000) * this.sampleRate;
      while ((this.blocks + 1) * BLOCK <= due) {
        for (const source of this.microphones) {
          source.microphone.read(this.input);
          for (const worklet of this.worklets) {
            // A browser runs only what is wired from a source through to the output.
            if (source.reaches(worklet) && worklet.reaches(this.destination)) {
              worklet.processor.process([[this.input]], [[new Float32Array(BLOCK)]], {});
            }
          }
        }
        this.blocks += 1;
      }
      for (const source of this.live) {
        if (source.until > this.currentTime) continue;
        this.live.delete(source);
        source.onended?.();
      }
    }
    // Seconds of sound still to come.
    get remaining() {
      return Math.max(0, ...[...this.live].map((source) => source.until - this.currentTime));
    }
    get audible() {
      return [...this.live].some((source) => source.from <= this.currentTime);
    }
    createGain() {
      return Object.assign(new Node(this), { gain: { value: 1 } });
    }
    createMediaStreamSource({ microphone }) {
      const source = Object.assign(new Node(this), { microphone });
      this.microphones.push(source);
      return source;
    }
    createBuffer(_channels, length, rate) {
      const data = new Float32Array(length);
      return { duration: length / rate, getChannelData: () => data };
    }
    createBufferSource() {
      const source = Object.assign(new Node(this), { buffer: null, onended: null, from: null, stopped: false });
      source.start = (at) => {
        source.from = Math.max(at, this.currentTime);
        source.until = source.from + source.buffer.duration;
        if (!source.reaches(this.destination)) return;
        this.sources.push(source);
        this.live.add(source);
      };
      source.stop = () => {
        if (source.from === null) throw new Error("InvalidStateError");
        source.stopped = true;
        this.live.delete(source);
      };
      return source;
    }
    async close() {
      if (this.state === "closed") throw new Error("InvalidStateError");
      this.state = "closed";
      clearInterval(this.timer);
      this.live.clear();
      for (const { port, inner } of this.worklets) {
        port.close();
        inner.close();
      }
    }
  }

  class AudioWorkletNode extends Node {
    constructor(ctx, name) {
      super(ctx);
      const Processor = ctx.processors.get(name);
      if (!Processor) throw new Error(`InvalidStateError: no processor called ${name}`);
      const { port1, port2 } = new MessageChannel();
      this.port = port1;
      this.inner = port2;
      portForNew = port2;
      this.processor = new Processor();
      ctx.worklets.push(this);
    }
  }
  return { AudioContext, AudioWorkletNode };
}

const asModule = (source) => `data:text/javascript;base64,${Buffer.from(source).toString("base64")}`;
let opened = 0;

// Runs the page's main.js. `load` returns a served file's text, so the code under
// test is what a browser would get. Only the address in its import line changes.
export async function openPage({ load, microphone, WebSocket, host, token = "", changed }) {
  const page = { load, rate: microphone.rate, contexts: [], microphone };
  page.elements = parsePage(await load("/"), changed);
  page.get = (id) => page.elements.get(id);
  page.lines = () =>
    page.get("transcript").children.map((row) => ({
      who: row.className,
      text: row.children.at(-1).textContent.trim(),
    }));
  page.get("token").value = token;
  const stand = {
    document: {
      getElementById: (id) => page.elements.get(id) ?? null,
      createElement: (tag) => new Element(tag),
      createTextNode: (text) => ({ textContent: text }),
    },
    navigator: { mediaDevices: { getUserMedia: async () => microphone.open() } },
    location: { protocol: "http:", host },
    WebSocket,
    ...audioClasses(page),
  };
  for (const [name, value] of Object.entries(stand)) {
    Object.defineProperty(globalThis, name, { value, configurable: true, writable: true });
  }
  const audio = asModule(await load("/audio.js"));
  const main = (await load("/main.js")).replace('"/audio.js"', `"${audio}"`);
  opened += 1;
  await import(asModule(`${main}\n// page ${opened}`));
  return page;
}
