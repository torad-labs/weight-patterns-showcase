"""Non-blocking socket client & state machine for emitting training states to a separate representation program.

Design invariants:
  - Total separation of concerns: training NEVER formats charts, writes UI files, polls JSONL,
    or recomputes traces for display. It only posts ground-truth state transitions already
    computed by the training loop to an external socket (Unix domain socket or loopback TCP).
  - Non-blocking & fault-isolated: posting a state transition enqueues in O(1) memory on a
    background daemon sender thread with length-prefixed binary framing (`uint32` length +
    UTF-8 payload). If the external representation program is offline, slow, or restarts
    mid-training, training NEVER blocks, crashes, or changes a single bit of weight math.
  - Zero token/vocab/answer-text/DTW/pass-cap code (`purity_guard.py --strict` clean).
"""
from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import queue
import socket
import struct
import threading
from typing import Any
import uuid
from zoneinfo import ZoneInfo

PROTOCOL_FORMAT = 'computational-trace-state-socket/1'
FRAME_HEADER = struct.Struct('>I')
FRAME_ACK = b'\x06'
FRAME_NACK = b'\x15'
MAX_FRAME_BYTES = 16 * 1024 * 1024  # 16 MiB defensive frame cap
CT = ZoneInfo('America/Chicago')

# Explicit finite state machine states and legal transitions
MACHINE_STATES = frozenset({
    'IDLE',
    'STARTING',
    'BASELINE_READY',
    'UPDATING_WEIGHTS',
    'STEP_MEASURED',
    'FINISHED',
    'FAILED',
})

STATE_TRANSITIONS: dict[str, tuple[frozenset[str], str]] = {
    'training_started': (
        frozenset({'IDLE', 'FINISHED', 'FAILED'}),
        'STARTING',
    ),
    'baseline_trace_ready': (
        frozenset({'STARTING'}),
        'BASELINE_READY',
    ),
    'layer_weights_updated': (
        frozenset({'BASELINE_READY', 'UPDATING_WEIGHTS', 'STEP_MEASURED'}),
        'UPDATING_WEIGHTS',
    ),
    'step_trace_measured': (
        frozenset({'BASELINE_READY', 'UPDATING_WEIGHTS', 'STEP_MEASURED'}),
        'STEP_MEASURED',
    ),
    'training_finished': (
        frozenset({'STARTING', 'BASELINE_READY', 'UPDATING_WEIGHTS', 'STEP_MEASURED'}),
        'FINISHED',
    ),
    'training_failed': (
        frozenset({'IDLE', 'STARTING', 'BASELINE_READY', 'UPDATING_WEIGHTS', 'STEP_MEASURED'}),
        'FAILED',
    ),
}

# Events that carry full step/baseline/terminal truth and must never be dropped when queue fills
CRITICAL_STATE_EVENTS = frozenset({
    'training_started',
    'baseline_trace_ready',
    'step_trace_measured',
    'training_finished',
    'training_failed',
})


def _now_iso_ct() -> str:
    return datetime.now(CT).isoformat()


def _clean_json_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _clean_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_json_value(v) for v in value]
    if hasattr(value, 'item') and callable(value.item):
        return _clean_json_value(value.item())
    return str(value)


def encode_frame(record: dict[str, Any]) -> bytes:
    """Encode one state message into a length-prefixed binary frame (`>I` byte length + UTF-8 JSON)."""
    body = json.dumps(record, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    if len(body) > MAX_FRAME_BYTES:
        raise ValueError(f'State frame too large ({len(body)} bytes > {MAX_FRAME_BYTES})')
    return FRAME_HEADER.pack(len(body)) + body


def parse_socket_endpoint(
    endpoint: str | None,
    *,
    allow_ephemeral_port: bool = False,
) -> tuple[str, Any] | None:
    """Parse an endpoint spec into `('unix', path)` or `('tcp', (host, port))`, or `None` if disabled.

    Accepted formats:
      - `unix:///path/to/socket.sock` or `/path/to/socket.sock`
      - `tcp://127.0.0.1:8794`
    """
    if not endpoint:
        return None
    spec = str(endpoint).strip()
    if not spec:
        return None
    if spec.startswith('unix://'):
        sock_path = spec[len('unix://'):]
        if not sock_path:
            raise ValueError('unix:// endpoint requires a socket path')
        return ('unix', sock_path)
    if spec.startswith('tcp://'):
        host_port = spec[len('tcp://'):]
        if ':' not in host_port:
            raise ValueError(f'tcp:// endpoint requires host:port, got {spec!r}')
        host, port_s = host_port.rsplit(':', 1)
        port = int(port_s)
        min_port = 0 if allow_ephemeral_port else 1
        if not host or not (min_port <= port <= 65535):
            raise ValueError(f'Invalid tcp:// host:port in {spec!r}')
        return ('tcp', (host, port))
    return ('unix', spec)


def extract_block_trace_snapshot(per_matrix_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract compact per-block computational trace coordinates already measured in a step (zero recomputation)."""
    blocks: list[dict[str, Any]] = []
    for rec in per_matrix_records:
        blocks.append(dict(
            position=int(rec['position']),
            matrix=str(rec['matrix']),
            initial_turn_gap_rms=round(float(rec.get('path_gap_rms', 0.0)), 6),
            distance_to_correct_answer_trace=round(float(rec.get('distance_to_correct_answer_trace', 0.0)), 6),
            distance_to_original_wrong_trace=round(float(rec.get('distance_to_original_wrong_trace', 0.0)), 6),
            initial_distance_between_wrong_and_correct=round(
                float(rec.get('initial_distance_between_wrong_and_correct', 0.0)), 6
            ),
            turn_distance_to_correct_answer_trace=round(
                float(rec.get('turn_distance_to_correct_answer_trace', 0.0)), 6
            ),
            turn_distance_to_original_wrong_trace=round(
                float(rec.get('turn_distance_to_original_wrong_trace', 0.0)), 6
            ),
            true_distance_closed_fraction=round(float(rec.get('true_distance_closed_fraction', 0.0)), 6),
            true_turn_distance_closed_fraction=round(
                float(rec.get('true_turn_distance_closed_fraction', 0.0)), 6
            ),
            forward_progress_along_gap=round(float(rec.get('active_along_matched_gap', 0.0)), 6),
            orthogonal_drift_rms=round(float(rec.get('path_wrong_orth_rms', 0.0)), 6),
            closer_to_correct_than_wrong_trace=bool(rec.get('closer_to_correct_than_wrong_trace', False)),
            remaining_group_gap_over_correct_resolution=round(
                float(rec.get('remaining_group_gap_over_correct_resolution', 0.0)), 6
            ),
            block_has_significant_wrong_correct_divergence=bool(
                rec.get('block_has_significant_wrong_correct_divergence', False)
            ),
            inside_correct_trace_resolution=bool(rec.get('inside_correct_trace_resolution', True)),
            right_trace_drift_rms=round(float(rec.get('right_step_rms', 0.0)), 6),
            prompt_trace_drift_rms=round(float(rec.get('prompt_step_rms', 0.0)), 6),
        ))
    return blocks


def extract_layer_update_payload(step: int, row: dict[str, Any]) -> dict[str, Any]:
    """Extract raw ground-truth state produced when one layer's weights are updated."""
    return dict(
        step=int(step),
        position=int(row['position']),
        layer=int(row['layer']),
        kind=str(row['kind']),
        matrix=str(row['matrix']),
        weights_written=bool(row['written']),
        changed_values=int(row.get('changed_values', 0)),
        weight_change_pct=round(float(row.get('dw_over_w_pct', 0.0)), 4),
        weight_change_stable_rank=round(float(row.get('dw_stable_rank', 0.0)), 4),
        held_out_loss_ratio=round(float(row.get('held_total_ratio', 1.0)), 5),
        initial_turn_gap_rms=round(float(row.get('path_gap_rms', 0.0)), 6),
        pre_forward_progress_along_gap=round(float(row.get('pre_path_wrong_proj', 0.0)), 5),
        post_forward_progress_along_gap=round(float(row.get('post_path_wrong_proj', 0.0)), 5),
        post_squared_error_closed_pct=round(float(row.get('post_path_sq_closed_pct', 0.0)), 3),
        post_orthogonal_drift_rms=round(float(row.get('post_path_orth_rms', 0.0)), 6),
        post_right_trace_drift_rms=round(float(row.get('post_corr_drift_rms', 0.0)), 6),
        post_prompt_trace_drift_rms=round(float(row.get('post_prompt_drift_rms', 0.0)), 6),
        seconds=round(float(row.get('seconds', 0.0)), 2),
    )


class TrainingStateClient:
    """Non-blocking socket client posting validated state-machine transitions to the representation server.

    When `endpoint` is None (and `WP_TRACE_SOCKET` is unset), the client tracks state transitions
    locally in memory with zero socket I/O so training runs completely standalone.
    """

    def __init__(
        self,
        *,
        run_name: str,
        endpoint: str | None = None,
        connect_timeout: float = 0.2,
        queue_size: int = 256,
    ) -> None:
        self.run_name = str(run_name)
        eff_endpoint = endpoint if endpoint is not None else os.environ.get('WP_TRACE_SOCKET')
        self.parsed_endpoint = parse_socket_endpoint(eff_endpoint)
        self.connect_timeout = float(connect_timeout)
        self.session_id = uuid.uuid4().hex[:16]
        self.state = 'IDLE'
        self._seq = 0
        self._state_lock = threading.Lock()
        self._replay_frames: list[tuple[int, bytes]] = []
        self._live_step_frames: list[tuple[int, bytes]] = []
        self._queue: queue.Queue[tuple[int, bytes] | None] = queue.Queue(maxsize=max(16, int(queue_size)))
        self._sock: socket.socket | None = None
        self._closed = False
        self._sent_frames = 0
        self._dropped_frames = 0
        self._worker: threading.Thread | None = None

        if self.parsed_endpoint is not None:
            self._worker = threading.Thread(
                target=self._sender_loop,
                name=f'trace-state-sender-{self.run_name}',
                daemon=True,
            )
            self._worker.start()

    @property
    def seq(self) -> int:
        return self._seq

    def post(self, event: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate the state-machine transition and enqueue a binary-framed state update (non-blocking)."""
        if event not in STATE_TRANSITIONS:
            raise ValueError(f'Unknown state event {event!r}; expected one of {sorted(STATE_TRANSITIONS)}')
        allowed_from, next_state = STATE_TRANSITIONS[event]
        with self._state_lock:
            if self.state not in allowed_from:
                raise ValueError(
                    f'Illegal training state transition {self.state!r} --({event})--> {next_state!r}; '
                    f'allowed source states: {sorted(allowed_from)}'
                )
            prev_state = self.state
            if event == 'training_started':
                self.session_id = uuid.uuid4().hex[:16]
                self._seq = 0
                self._replay_frames = []
                self._live_step_frames = []
            self.state = next_state
            self._seq += 1
            seq = self._seq
            record = dict(
                format=PROTOCOL_FORMAT,
                session_id=self.session_id,
                seq=seq,
                timestamp_ct=_now_iso_ct(),
                run=self.run_name,
                event=event,
                prev_state=prev_state,
                state=next_state,
                payload=_clean_json_value(payload),
            )
            frame = encode_frame(record) if self.parsed_endpoint is not None else b''
            if frame:
                if event in ('training_started', 'baseline_trace_ready', 'step_trace_measured'):
                    self._replay_frames.append((seq, frame))
                    if event == 'step_trace_measured':
                        self._live_step_frames = []
                elif event == 'layer_weights_updated':
                    self._live_step_frames.append((seq, frame))
                    if len(self._live_step_frames) > 128:
                        self._live_step_frames = self._live_step_frames[-128:]

        if self.parsed_endpoint is not None and not self._closed:
            item = (seq, frame)
            try:
                self._queue.put_nowait(item)
            except queue.Full:
                if event in CRITICAL_STATE_EVENTS:
                    # Evict one stale intermediate frame to preserve step/baseline/terminal truth
                    try:
                        self._queue.get_nowait()
                        self._dropped_frames += 1
                    except queue.Empty:
                        pass
                    try:
                        self._queue.put_nowait(item)
                    except queue.Full:
                        self._dropped_frames += 1
                else:
                    self._dropped_frames += 1
        return record

    def _connect(self) -> socket.socket | None:
        if self.parsed_endpoint is None:
            return None
        kind, addr = self.parsed_endpoint
        sock: socket.socket | None = None
        try:
            if kind == 'unix':
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            else:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(self.connect_timeout)
            sock.connect(addr)
            sock.settimeout(max(self.connect_timeout, 0.5))
            return sock
        except OSError:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
            return None

    def _close_sock(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def _write_and_wait_ack(self, sock: socket.socket, frame: bytes) -> str:
        """Send one framed update and await its 1-byte server ACK ('ok', 'nack', or 'broken')."""
        try:
            sock.sendall(frame)
            ack = sock.recv(1)
        except OSError:
            return 'broken'
        if ack == FRAME_ACK:
            return 'ok'
        if ack == FRAME_NACK:
            return 'nack'
        return 'broken'

    def _snapshot_replay_before(self, seq: int) -> list[bytes]:
        with self._state_lock:
            combined = list(self._replay_frames) + list(self._live_step_frames)
        combined.sort(key=lambda pair: pair[0])
        return [f for s, f in combined if s < seq]

    def _send_frame(self, seq: int, frame: bytes) -> bool:
        for _ in range(2):
            just_connected = False
            if self._sock is None:
                self._sock = self._connect()
                if self._sock is None:
                    return False
                just_connected = True
            if just_connected:
                replay_ok = True
                for hist_frame in self._snapshot_replay_before(seq):
                    res = self._write_and_wait_ack(self._sock, hist_frame)
                    if res == 'broken':
                        self._close_sock()
                        replay_ok = False
                        break
                if not replay_ok:
                    continue
            status = self._write_and_wait_ack(self._sock, frame)
            if status == 'ok':
                self._sent_frames += 1
                return True
            if status == 'nack':
                return False
            self._close_sock()
        return False

    def _sender_loop(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    break
                seq, frame = item
                if not self._send_frame(seq, frame):
                    self._dropped_frames += 1
            finally:
                self._queue.task_done()
        self._close_sock()

    def close(self, *, flush_timeout: float = 1.0) -> None:
        """Flush pending frames up to `flush_timeout` seconds and close the socket cleanly."""
        if self._closed:
            return
        self._closed = True
        if self._worker is not None:
            try:
                self._queue.put(None, timeout=max(0.05, float(flush_timeout)))
            except queue.Full:
                pass
            self._worker.join(timeout=max(0.05, float(flush_timeout)))
            self._close_sock()
