"""Client play-ack cursor and the text prefix the caller has actually heard."""

from dataclasses import dataclass


@dataclass(slots=True)
class ClosedCallSnapshot:
    """Last closed socket. Tests read frames and play-acks after teardown."""

    session_id: str
    frames_accepted: int
    acked_frame: int


@dataclass(frozen=True, slots=True)
class _Chunk:
    start_frame: int
    end_frame: int
    text: str


class PlaybackCursor:
    """Highest play-stream frame the client has started to play.

    Starts at -1 so frame 0 is a real first ack. Acks that go backwards are
    ignored. An ack ahead of any sent chunk is ignored and counted by the
    caller. Frame numbers never restart inside a call: after a barge-in, a late
    ack for discarded audio still names a discarded frame.
    """

    __slots__ = ("_chunks", "_floor", "_sent_max", "acked_frame")

    def __init__(self) -> None:
        self.acked_frame = -1
        self._sent_max = -1
        self._floor = 0
        self._chunks: list[_Chunk] = []

    @property
    def has_chunks(self) -> bool:
        return bool(self._chunks)

    def note_chunk(self, start_frame: int, end_frame: int, text: str) -> None:
        if start_frame < 0 or end_frame < start_frame:
            raise ValueError("chunk frame range is invalid")
        self._chunks.append(_Chunk(start_frame=start_frame, end_frame=end_frame, text=text))
        if end_frame > self._sent_max:
            self._sent_max = end_frame

    def begin_utterance(self) -> None:
        """Forget finished text so a prefix covers one agent utterance only."""
        self._chunks.clear()

    def discard(self, next_frame: int) -> None:
        """Barge-in: forget the text and ignore acks below ``next_frame``."""
        self._chunks.clear()
        self._floor = next_frame

    def reset(self) -> None:
        """Restart the frame clock at 0. Only eval drivers without a socket do this."""
        self.acked_frame = -1
        self._sent_max = -1
        self._floor = 0
        self._chunks.clear()

    def ack(self, frame_index: int) -> bool:
        """Apply a play ack. False when the index is ahead of sent or was discarded."""
        if frame_index < 0:
            raise ValueError("frame_index must be >= 0")
        if frame_index < self._floor:
            return False
        if self._chunks and frame_index > self._sent_max:
            return False
        if frame_index > self.acked_frame:
            self.acked_frame = frame_index
        return True

    def prefix_for_ack(self, acked_frame: int) -> str:
        """Text whose frames are at or before ``acked_frame``. Empty if unmapped."""
        if acked_frame < 0 or not self._chunks:
            return ""
        parts: list[str] = []
        for chunk in self._chunks:
            if acked_frame < chunk.start_frame:
                break
            span = chunk.end_frame - chunk.start_frame + 1
            if acked_frame >= chunk.end_frame:
                parts.append(chunk.text)
                continue
            take = acked_frame - chunk.start_frame + 1
            chars = int(len(chunk.text) * take / span)
            parts.append(chunk.text[:chars])
            break
        return " ".join(parts)
