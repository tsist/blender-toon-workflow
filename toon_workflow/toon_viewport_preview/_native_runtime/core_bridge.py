"""Process-local prototype installer. Use only in a disposable Blender host."""
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
from os import environ
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

from .lifecycle.native_scope import Cancellation, NativeLibrary
from .geometry.geometry_hooks import install as geometry_install
from .visibility.hook import installed as visibility_install
from . import phase_hooks
from . import raster_hooks
from .stream.style_hooks import install as install_style
from .object_job.interval_hooks import install as install_intervals
from .author_job.material_columns import install as install_material_columns
from .author_job.phase_io.columns import install as install_phase_io
from .author_job.layer_pack.layer_routes import install as install_layer_routes
from .object_job.source_stream.stream_hooks import install as install_source_stream
from .object_job.projection_connectivity.connectivity_hooks import install as install_connectivity
from .object_job.bulk_job.coverage.coverage_hooks import install as install_coverage
from .capture_job.hook import installed as capture_install
from .trial_build import native_library

HERE=Path(__file__).resolve().parent
_installation = Lock()


@contextmanager
def install(pencil,adapter):
    if not _installation.acquire(blocking=False):
        raise RuntimeError('The process already owns one Toon native installation')
    dll = cancellation = addon = None
    stack = ExitStack()

    def retire():
        try:
            try:
                if cancellation is not None:
                    cancellation.cancel()
                if dll is not None:
                    dll.cancel_owned_jobs()
                # The viewport manager owns Python continuations that may
                # still copy borrowed native results between individual calls.
                if addon is not None and getattr(addon, '_phase_jobs', None) is not None:
                    addon._stop_phase_jobs()
            finally:
                if dll is not None:
                    dll.quiesce()
        finally:
            try:
                stack.close()
            finally:
                try:
                    if dll is not None:
                        dll.close()
                finally:
                    _installation.release()

    try:
        dll = NativeLibrary(native_library())
        cancellation = Cancellation(dll)
        stack.callback(cancellation.close)
        runtime=SimpleNamespace(metrics={},dll=dll,cancel=cancellation.cancel,frame_plan_scope=nullcontext)
        runtime.geometry=geometry_install(pencil,dll,stack)
        runtime.connectivity=install_connectivity(pencil,dll,stack,runtime.metrics)
        from .object_job.triangle_winding.bridge import install as install_winding
        runtime.object_winding = install_winding(pencil, dll, stack, runtime.metrics, cancellation.address)
        addon = pencil('addon')
        from unittest.mock import patch as _pinned_patch
        stack.enter_context(_pinned_patch.object(addon,'_current_probe_q',dll.text_comparator()))
        stack.callback(setattr,addon,'_text_proof_q',None)
        frame_job = environ.get('TOON_AUDIT_FRAME_JOB') == '1'
        sequence_job = environ.get('TOON_AUDIT_SEQUENCE_JOB') == '1'
        if sequence_job:
            from .object_job.perspective_frame_job import install as install_perspective
            install_perspective(pencil, dll, stack, runtime.metrics, cancel_token=cancellation.address)
        install_intervals(pencil,dll,stack,runtime.metrics)
        from .object_job.exact_window import install as install_exact_window
        install_exact_window(pencil,stack,runtime.metrics)
        install_source_stream(pencil,dll,stack,runtime.metrics)
        if environ.get('TOON_AUDIT_ORTHO_SOURCE') == '1':
            from .object_job.ortho_source.source_hooks import install as install_ortho
            install_ortho(pencil,stack,runtime.metrics)
        if frame_job:
            from .object_job.source_stream.frame_columns import install as install_frame_columns
            install_frame_columns(pencil, dll, stack, runtime.metrics, cancel_token=cancellation.address,
                                  borrow_sources=environ.get('TOON_AUDIT_BORROW_SOURCES') == '1')
            from .object_job.frame_projection import install as install_frame_projection
            install_frame_projection(pencil, dll, stack, runtime.metrics, cancel_token=cancellation.address)
        if environ.get('TOON_AUDIT_FRAME_COVERAGE') == '1':
            from .object_job.frame_coverage.frame_hooks import install as install_frame_coverage
            install_frame_coverage(pencil,dll,stack,runtime.metrics,cancel_token=cancellation.address)
        elif environ.get('TOON_AUDIT_COVERAGE_PAGE') == '1':
            install_coverage(pencil,dll,stack,runtime.metrics)
        if environ.get('TOON_AUDIT_INTERVAL_OUTPUT') == '1':
            from .object_job.interval_output.output_hooks import install as install_output
            install_output(pencil,dll,stack,runtime.metrics,cancel_token=cancellation.address,
                           native_pack=environ.get('TOON_AUDIT_NATIVE_PACK') == '1',
                           orthographic=environ.get('TOON_AUDIT_ORTHO_OUTPUT') == '1',
                           native_exact=environ.get('TOON_AUDIT_NATIVE_EXACT') == '1')
        runtime.topology=stack.enter_context(capture_install(dll,pencil))
        access_mode = environ.get('TOON_AUDIT_CAPTURE_ACCESS')
        if environ.get('TOON_AUDIT_DERIVED_COLUMNS') == '1':
            from .capture_job.derived_columns.hook import install as install_derived
            animation_policy = None
            if sequence_job:
                from .capture_job.deformation_stream import install as install_deformation
                from .capture_job.animation_authority import Policy
                animation_policy = Policy(runtime.metrics, dense_tessellation_visits=3)
                install_deformation(dll, stack, runtime.metrics)
            install_derived(pencil,dll,stack,runtime.metrics,access=access_mode or 'copied',animation_policy=animation_policy)
        elif access_mode:
            from .capture_job.render_access import install as install_capture_probe
            install_capture_probe(pencil,stack,runtime.metrics,access_mode)
        phase_hooks.install(pencil,dll,stack,cancellation.address,runtime.metrics)
        if environ.get('TOON_AUDIT_DOMAIN_INPUT') == '1':
            from .author_job.domain_input.domain_input import install as install_domains
            from .viewport.cancel_request.ticket import native_cancel_address
            install_domains(pencil,dll,stack,runtime.metrics,cancel_address=cancellation.address,
                            request_cancel_address=native_cancel_address)
        install_phase_io(pencil,stack,runtime.metrics,phase_frame=environ.get('TOON_AUDIT_PHASE_FRAME') == '1')
        if environ.get('TOON_AUDIT_PHASE_FRAME') == '1':
            from .author_job.phase_io.frame_boundary import install as install_frame_phase
            install_frame_phase(pencil,dll,stack,runtime.metrics,cancellation.address)
        if environ.get('TOON_AUDIT_MIXED_PHASE') == '1':
            from .author_job.phase_io.mixed_routes.lookup import install as install_mixed
            install_mixed(pencil,stack,runtime.metrics)
        if frame_job:
            from .author_job.frame_source.input_columns import install as install_frame_sources
            install_frame_sources(pencil, stack, runtime.metrics)
            from .author_job.frame_source.short_boundary import install as install_short_boundary
            install_short_boundary(pencil, stack, runtime.metrics)
        raster_hooks.install(pencil,dll,stack,runtime.metrics)
        install_style(pencil,dll,stack,runtime.metrics,layer_stream=environ.get('TOON_AUDIT_LAYER_STREAM') == '1',
                      cancel_address=cancellation.address, native_parent_inputs=sequence_job)
        install_material_columns(pencil,stack,runtime.metrics)
        if frame_job:
            from .stream.material_policy import install as install_layer_policy
            install_layer_policy(pencil, dll, stack, runtime.metrics, cancel_address=cancellation.address)
        install_layer_routes(pencil,stack,runtime.metrics)
        if sequence_job:
            from .author_job.native_route_job import install as install_author_routes
            from .viewport.cancel_request.ticket import native_cancel_address
            install_author_routes(pencil, dll, stack, runtime.metrics, workers=8,
                                  cancel_address=cancellation.address, request_cancel_address=native_cancel_address)
        if environ.get('TOON_AUDIT_RESIDENT_BRUSH') == '1':
            if hasattr(dll, 'toon_resident_brush_frame_abi'):
                from .author_job.resident_layer.brush_frame import install as install_brush_frame
                install_brush_frame(pencil, dll, stack, runtime.metrics, cancel_address=cancellation.address,
                                    activation=lambda: environ.get('TOON_OUTLINE_NATIVE_BRUSH_FRAME') == '1')
            else:
                from .author_job.resident_layer.resident_brush import install as install_brush
                install_brush(pencil, dll, stack, runtime.metrics, cancel_address=cancellation.address)
        if environ.get('TOON_AUDIT_FRAME_PLAN') == '1':
            from .author_job.frame_plan.job import frame_scope, install as install_frame_plan
            install_frame_plan(pencil, stack, runtime.metrics, entry=(adapter('joint_line_adapter'), 'draw_bundle'))
            runtime.frame_plan_scope = partial(frame_scope, runtime.metrics)
        from .author_job.contact_frame.job import install as install_contact_frame
        install_contact_frame(pencil, dll, stack, runtime.metrics, cancel_address=cancellation.address)
        runtime.visibility=stack.enter_context(visibility_install(dll,pencil,adapter))
        yield runtime
    finally:
        if dll is None:
            retire()
        else:
            dll.finish_on_owner(retire)

