# SPDX-License-Identifier: GPL-3.0-or-later
"""Submit detached mesh bounds before the main thread finishes author data."""

from dataclasses import dataclass
from threading import Lock
from time import perf_counter_ns

from .early_world import EarlyWorld, NativeWorldCall


MESH_FLAG = 'TOON_VIEWPORT_EARLY_WORLD_PIECES'


class MeshPiece:
    def __init__(self, engine, handle, lease):
        self.engine, self.handle, self.lease = engine, handle, lease
        self.started = self.finished = 0
        self._lock = Lock()
        self._cancelled = False

    def build(self, packet):
        self.started = perf_counter_ns()
        try:
            self.engine._build_mesh_piece(self.handle, packet)
        finally:
            self.finished = perf_counter_ns()

    def cancel(self):
        with self._lock:
            if not self._cancelled:
                self._cancelled = True
                self.engine._piece_cancel(self.handle)


@dataclass(frozen=True, slots=True)
class PendingPiece:
    piece: MeshPiece
    ready: object

    def cancel(self):
        self.piece.cancel()
        self.ready.cancel()


class StagedWorld(EarlyWorld):
    def __init__(self, count, executor, engine):
        super().__init__(count, executor, self._scene_call, engine.cancelled)
        self._engine = engine
        self._pieces = []

    def _append(self, packet):
        pending = None
        piece = None
        try:
            piece = self._engine._new_mesh_piece()
            pending = PendingPiece(piece, self._executor.submit(piece.build, packet))
        except (MemoryError, OSError, RuntimeError):
            if piece is not None:
                piece.cancel()
        self._pieces.append(pending)
        super()._append(packet)

    def _scene_call(self):
        # A single executor queues every piece ahead of the scene that uses it.
        # The snapshot holds the native leases even if capture withdraws a mesh.
        pending = tuple(self._pieces)

        def capture(meshes, handle):
            if any(item is None for item in pending):
                raise MemoryError('An incremental world piece could not be scheduled')
            for item in pending:
                item.ready.result()
            return self._engine._capture(meshes, handle, tuple(item.piece.handle for item in pending))

        return NativeWorldCall(self._engine, capture)

    def _discard_last(self, packet):
        if len(self._rows) > self._confirmed and self._rows[-1] is packet:
            super()._discard_last(packet)
            item = self._pieces.pop()
            if item is not None:
                item.cancel()

    def receipt(self, capture_end, *, enabled=True):
        receipt = super().receipt(capture_end, enabled=enabled)
        built = [item.piece for item in self._pieces if item is not None and item.piece.finished]
        receipt.update(world_early_piece_rows=len(built),
                       world_early_piece_ms=sum(p.finished-p.started for p in built)/1e6,
                       world_early_piece_overlap_ms=sum(max(0, min(p.finished, capture_end)-p.started)
                                                        for p in built)/1e6)
        return receipt

    def close(self):
        super().close()
        for item in self._pieces:
            if item is not None:
                item.cancel()
        self._pieces.clear()
