"""A second listen for phone numbers, by a model that may only answer in digits.

The streaming recognizer learned English from audiobooks and hears a lone "four" as "call" or
"paul". Parakeet, trained on conversations and phone calls too, is asked what was said when a
number is expected. It is not asked for a sentence: its scores are searched for the best path
through a small grammar of digits and the words people put around them. "F, nine, three"
becomes 5 9 3, because "F" is not in the grammar and "five" is the closest thing that is.

Something else, such as "can I speak to a person", fits the grammar badly. Then there is no
answer and the first recognizer's words stand.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import structlog
from numpy.typing import NDArray

_LOG = structlog.get_logger("models.number_reader")

Floats = NDArray[np.float32]
Ints = NDArray[np.int64]
ReadFn = Callable[[bytes], str]

DIGIT_WORDS = (
    "zero",
    "oh",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
)
# Said as part of a number, and read by nlp.phone_number.
_LARGER = (
    "double triple hundred ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen "
    "nineteen twenty thirty forty fifty sixty seventy eighty ninety"
)
_AROUND = (
    "uh um and it's its is my number the yes yeah no sure okay area code then it that's phone "
    "please so well sorry not wrong"
)
LARGER_WORDS = tuple(_LARGER.split())
# How much worse than the model's own free choice the grammar may be, for each digit found.
# Numbers by real people are nearly all under 0.5. The closest other sentence, "one moment
# please", is at 14.
MAX_LOSS = 3.0
# Longer than anybody takes to say a number twice.
_MAX_S = 20.0

_RATE = 16000
_FFT = 512
_HOP = 160
_MELS = 80
_NEVER = -1e9


def _mel_filters() -> Floats:
    """Slaney's triangles, as in the model's training: linear to 1 kHz, then logarithmic."""
    step = np.log(6.4) / 27.0
    top = 15.0 + np.log(_RATE / 2 / 1000.0) / step
    marks = np.linspace(0.0, top, _MELS + 2)
    edges = np.where(marks < 15.0, marks * 200.0 / 3.0, 1000.0 * np.exp((marks - 15.0) * step))
    bins = np.linspace(0.0, _RATE / 2, _FFT // 2 + 1)
    rows = []
    for low, peak, high in zip(edges[:-2], edges[1:-1], edges[2:], strict=True):
        slope = np.minimum((bins - low) / (peak - low), (high - bins) / (high - peak))
        rows.append(np.maximum(0.0, slope) * 2.0 / (high - low))
    return np.asarray(rows, dtype=np.float32)


_FILTERS = _mel_filters()
_WINDOW = np.zeros(_FFT)
_WINDOW[56:456] = np.hanning(400)


def features(samples: Floats) -> Floats:
    """Log mel energies, one row of 80 for each 10 ms, each band with mean 0 and spread 1.

    So a quiet voice and a loud one look the same.
    """
    sharp = np.concatenate([samples[:1], samples[1:] - 0.97 * samples[:-1]])
    padded = np.pad(sharp, _FFT // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, _FFT)[::_HOP][:-1] * _WINDOW
    power = np.abs(np.fft.rfft(frames)) ** 2
    mel = np.log(power @ _FILTERS.T + 2.0**-24)
    spread = mel.std(axis=0, ddof=1) + 1e-5
    return np.asarray((mel - mel.mean(axis=0)) / spread, dtype=np.float32)


class NumberGrammar:
    """Any order of the words above, spelled in the model's own word pieces.

    A graph whose node 0 lies between two words. Each arc is one word piece, and every way to
    cut a word into pieces is in it. ``read`` is a Viterbi search with the usual CTC rules: a
    piece may last, blanks may lie between pieces, and the same piece twice needs a blank.
    """

    def __init__(self, tokens: Sequence[str]) -> None:
        self.words = (*DIGIT_WORDS, *LARGER_WORDS, *_AROUND.split())
        self._blank = len(tokens) - 1
        pieces = {token: index for index, token in enumerate(tokens)}
        arcs: list[tuple[int, int, int, int]] = []
        nodes = 1
        for number, word in enumerate(self.words):
            for spelled in (f"\u2581{word}", f"\u2581{word.capitalize()}"):
                end = len(spelled)
                places = [0, *range(nodes, nodes + end - 1), 0]
                nodes += end - 1
                arcs += [
                    (pieces[piece], places[at], places[to], number if to == end else -1)
                    for at in range(end)
                    for to in range(at + 1, end + 1)
                    if (piece := spelled[at:to]) in pieces
                ]
        arcs += [(pieces[mark], 0, 0, -1) for mark in ",.?" if mark in pieces]
        # Sorted by the node they lead to, so the best way into a node is one reduceat.
        arcs.sort(key=lambda arc: arc[2])
        table = np.asarray(arcs, dtype=np.int64)
        self._piece, self._from, self._to, self._word = table.T
        self._reached, self._starts = np.unique(self._to, return_index=True)
        self._group = np.repeat(
            np.arange(self._reached.size), np.diff(np.append(self._starts, len(arcs)))
        )
        self._nodes = nodes

    def read(self, scores: Floats) -> tuple[list[str], float]:
        """The best words, and how much worse they are than the model's free choice."""
        arcs = self._piece.size
        # Best score so far inside each arc, and at each node after a blank.
        inside = np.full(arcs, _NEVER)
        rested = np.full(self._nodes, _NEVER)
        rested[0] = 0.0
        arc_from = np.zeros((len(scores), arcs), dtype=np.int64)
        node_from = np.zeros((len(scores), self._nodes), dtype=np.int64)
        for time, row in enumerate(scores):
            arrived, by = self._arrivals(inside)
            straight = arrived[self._from]
            repeats = self._piece[by[self._from]] == self._piece
            straight = np.where(repeats, _NEVER, straight)
            pause = rested[self._from]
            entered = np.maximum(pause, straight)
            # -2: the same piece goes on. -1: after a blank. Else: straight after that arc.
            arc_from[time] = np.where(
                inside >= entered, -2, np.where(pause >= straight, -1, by[self._from])
            )
            node_from[time] = np.where(rested >= arrived, -1, by)
            inside = np.maximum(inside, entered) + row[self._piece]
            rested = np.maximum(rested, arrived) + row[self._blank]
        arrived, by = self._arrivals(inside)
        best = max(float(rested[0]), float(arrived[0]))
        last = -1 if rested[0] >= arrived[0] else int(by[0])
        words = self._trace(arc_from, node_from, last)
        return words, float(scores.max(axis=1).sum()) - best

    def _arrivals(self, inside: NDArray[np.float64]) -> tuple[NDArray[np.float64], Ints]:
        """The best arc that ends in each node."""
        tops = np.maximum.reduceat(inside, self._starts)
        hits = np.flatnonzero(inside == tops[self._group])
        groups, first = np.unique(self._group[hits], return_index=True)
        arrived = np.full(self._nodes, _NEVER)
        by = np.zeros(self._nodes, dtype=np.int64)
        arrived[self._reached] = tops
        by[self._reached[groups]] = hits[first]
        return arrived, by

    def _trace(self, arc_from: Ints, node_from: Ints, arc: int) -> list[str]:
        words: list[str] = []
        node = 0
        for time in range(len(arc_from) - 1, -1, -1):
            if arc < 0:
                arc = int(node_from[time][node])
                continue
            came = int(arc_from[time][arc])
            if came == -2:
                continue
            if self._word[arc] >= 0:
                words.append(self.words[self._word[arc]])
            node, arc = int(self._from[arc]), came
        return words[::-1]


def spoken_number(words: Sequence[str], loss: float) -> str:
    """The words in the recognizer's own form, or nothing when this was no number."""
    digits = sum(word in DIGIT_WORDS or word in LARGER_WORDS for word in words)
    return " ".join(words).upper() if digits and loss <= MAX_LOSS * digits else ""


class NumberReader:
    """One ONNX session for the process, in its own thread."""

    def __init__(self, *, read: ReadFn | None, timeout_s: float, name: str = "none") -> None:
        if timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")
        self.available = read is not None
        self.model_name = name
        self._read = read
        self._timeout_s = timeout_s
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="number")

    @classmethod
    def unavailable(cls) -> NumberReader:
        return cls(read=None, timeout_s=1.0)

    @classmethod
    def load(cls, model: Path, tokens: Path, *, threads: int, timeout_ms: int) -> NumberReader:
        for path in (model, tokens):
            if not path.is_file():
                raise FileNotFoundError(f"number reader file missing: {path}")
        read = load_reader(model, tokens, threads=threads)
        # The first run sets up the session. Do it before the first caller.
        read(bytes(_RATE * 2))
        return cls(read=read, timeout_s=timeout_ms / 1000.0, name=model.name)

    async def read(self, pcm: bytes) -> str:
        """What was said if it was a number, else nothing. Late or broken is nothing too."""
        if self._read is None or len(pcm) < _RATE // 5:
            return ""
        recent = pcm[-int(_MAX_S * _RATE) * 2 :]
        loop = asyncio.get_running_loop()
        try:
            return await asyncio.wait_for(
                loop.run_in_executor(self._executor, self._read, recent), timeout=self._timeout_s
            )
        except TimeoutError:
            _LOG.warning("number_timeout", timeout_s=self._timeout_s)
        except Exception as exc:
            _LOG.error("number_failed", error=type(exc).__name__)
        return ""

    def close(self) -> None:
        self._executor.shutdown(wait=False)


def load_reader(model: Path, tokens: Path, *, threads: int) -> ReadFn:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    lines = tokens.read_text(encoding="utf-8").splitlines()
    grammar = NumberGrammar([line.rsplit(" ", 1)[0] for line in lines])

    def read(pcm: bytes) -> str:
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        rows = features(samples)
        length = np.asarray([len(rows)], dtype=np.int64)
        (scores,) = session.run(None, {"audio_signal": rows.T[None], "length": length})
        return spoken_number(*grammar.read(scores[0]))

    return read
