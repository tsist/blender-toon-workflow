# SPDX-License-Identifier: GPL-3.0-or-later
"""Overlap independent world intersections and a detached render Object partition."""

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import closing
from os import environ
from threading import Event

from . import _candidate_runtime, object_view
from .phase_jobs import PhaseCancelled
from .resident_parent.owner import close_geometry


def _source_steps(geometry, capture, frozen_tables):
    if frozen_tables is None:
        return capture(geometry.meshes)
    return frozen_tables.intersection_steps(geometry.meshes, capture)


def capture_steps(geometry, plan, frame, capture, frozen_tables=None, *, phase_builder=None):
    """Run the original world capture, optionally with an independent Object job."""
    if (environ.get('TOON_RENDER_OVERLAP_OBJECT_INTERSECTION', '1') != '1'
            or getattr(geometry, 'evaluation', None) != 'RENDER'
            or (frozen_tables is not None and frozen_tables.intersections is not None)):
        geometry.intersection_sources = yield from _source_steps(geometry, capture, frozen_tables)
        return

    original_owner = getattr(geometry, 'object_parent_owner', None)
    committed = False
    try:
        prepared = yield from object_view.prepare_input_steps(
            geometry, plan, frame['view'], frame['mvp'], frame['width'], frame['height'],
            frame['perspective'], readonly=True)
        if prepared is None or prepared.cached is not None:
            geometry.intersection_sources = yield from _source_steps(geometry, capture, frozen_tables)
            committed = True
            return

        stop = Event()

        def checkpoint():
            if stop.is_set():
                raise PhaseCancelled('render Object classification cancelled')

        with (ThreadPoolExecutor(max_workers=1, thread_name_prefix='toon-render-object') as pool,
              _candidate_runtime.render_object_ticket(PhaseCancelled) as native_ticket):
            phase_result = None
            if phase_builder is None:
                job = pool.submit(native_ticket.run, object_view.classify_render, prepared.payload, checkpoint)
            else:
                parents = Future()
                job = pool.submit(native_ticket.run, object_view.classify_render, prepared.payload, checkpoint, parents.set_result)

            def capture_and_join(meshes):
                nonlocal phase_result
                # Complete both independent results before FrozenMeshTables may
                # admit the world sources or the geometry may expose either.
                with closing(capture(meshes)) as stream:
                    while True:
                        if job.done():
                            job.result()
                        try:
                            event = next(stream)
                        except StopIteration as end:
                            world = end.value
                            break
                        yield event
                if phase_builder is not None:
                    while not parents.done() and not job.done():
                        yield dict(stage='object-parent-wait')
                        wait((parents,job),timeout=.025,return_when=FIRST_COMPLETED)
                    if job.done():
                        finished, _ = job.result()
                    else:
                        finished = None
                    notified = parents.done()
                    masks = parents.result() if notified else finished
                    # A compatible classifier may only publish its final
                    # partition. Preserve the original serial phase input.
                    yield dict(stage='chain-phase-with-object', concurrent=not job.done(),
                               parent_notification=notified)
                    phase_result = phase_builder((masks,world))
                while not job.done():
                    yield dict(stage='object-classify-wait')
                    wait((job,), timeout=.025)
                partition, stats = job.result()
                yield object_view.classify_observation(partition, prepared.payload, stats)
                return world

            try:
                world = yield from _source_steps(geometry, capture_and_join, frozen_tables)
                partition, _ = job.result()
            finally:
                stop.set()
        geometry.__dict__.update(intersection_sources=world, object_partition=(prepared.stamp, partition))
        committed = True
        return phase_result
    finally:
        if not committed and getattr(geometry, 'object_parent_owner', None) is not original_owner:
            close_geometry(geometry)
