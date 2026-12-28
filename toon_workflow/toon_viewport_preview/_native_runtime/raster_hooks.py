import ctypes as ct
from inspect import getsource
from os import environ
from time import perf_counter
from unittest.mock import patch
from weakref import WeakKeyDictionary

import numpy as np

class Extra(ct.Structure):
    _fields_ = [('data',ct.c_void_p),('components',ct.c_int)]

class Layer(ct.Structure):
    _fields_ = [(name,ct.c_void_p) for name in ('projected','world','supports','widths','alpha','sourceAlpha',
                'preclassified','policy','rgb','constantColor','matrixW','extra')] + [
                    ('extraCount',ct.c_int),('brush',ct.c_int),('first',ct.c_int)]


class FrameLayer(ct.Structure):
    _fields_ = [('layer', Layer), ('count', ct.c_int)]


def describe(layer, alpha_ids, matrix_w, first, end, extra):
    count = end - first
    sliced = slice(first, end)

    def column(key, width):
        if key not in layer:
            return None
        result = np.ascontiguousarray(layer[key][sliced], np.float32)
        if result.size != count * width:
            raise ValueError(f'Unexpected record shape for {key}: {result.shape}')
        return result

    cols = [column(key, width) for key, width in (
        ('projected', 6), ('world', 6), ('supports', 2), ('widths', 2), ('alphas', 2))]
    alpha = np.ascontiguousarray(alpha_ids[sliced], np.float32)
    color = np.ascontiguousarray(layer['color'], np.float32)
    if alpha.size != count or color.size < 3:
        raise ValueError('Invalid sourceAlpha or base color')
    cols += [alpha, column('preclassified', 1), column('line_function_policy', 1),
             column('rgb_endpoints', 6), color, matrix_w]
    extras = [np.ascontiguousarray(item, np.float32) for item in extra]
    if any(item.ndim != 2 or len(item) != count for item in extras):
        raise ValueError('Invalid extra column')
    columns = (Extra * len(extras))(*(Extra(item.ctypes.data, item.shape[1]) for item in extras))
    desc = Layer(*(item.ctypes.data if item is not None else None for item in cols),
                 ct.addressof(columns), len(extras), int('brush_effect_rows' in layer), first)
    return desc, (cols, extras, columns)


def _rewrite_renderer(drawing, stack, atlas):
    # Anchors are specific to the checked-in 57 derivation. A different
    # Renderer must opt in with its own verified addressing and draw order.
    def bind(name, replacements):
        source = getsource(getattr(drawing.Renderer, name))
        for old, new in replacements:
            if source.count(old) != 1:
                raise RuntimeError(f'Frame record atlas anchor moved in {name}: {old.strip()}')
            source = source.replace(old, new)
        namespace = {}
        # Keep literal shader indentation. The coverage and material adapters
        # splice into those sources at exact, shared anchor lines.
        method_source = 'class AtlasMethods:\n' + source
        exec(compile(method_source, drawing.__file__, 'exec'), vars(drawing), namespace)
        method = namespace['AtlasMethods'].__dict__[name]
        if '__class__' in method.__code__.co_freevars:
            raise RuntimeError(f'Renderer method {name} requires its original class context')
        stack.enter_context(patch.object(drawing.Renderer, name, method))

    stack.enter_context(patch.object(drawing, '_frame_raster_atlas', atlas, create=True))
    bind('__init__', (
        ("constants=[('VEC4','viewport'),('VEC4','strokeCoverage')]",
         "constants=[('VEC4','viewport'),('VEC4','strokeCoverage'),('INT','linePrimitiveBase')]"),
        ('int base=gl_InstanceID*', 'int base=(linePrimitiveBase+gl_InstanceID)*'),
    ))
    bind('render_steps', (
        ("        yield dict(stage='gpu-upload',layers=len(checked))\n",
         "        yield dict(stage='gpu-upload',layers=len(checked))\n"
         '        record_atlas, record_offsets = _frame_raster_atlas(self, checked, alpha_by_layer, matrix)\n'),
        ('                cached = {} if samples > 1',
         '                cached = {} if record_atlas is None and samples > 1'),
        ('                        records = cached.get(first) if cached is not None else None',
         '                        records = record_atlas if record_atlas is not None else (\n'
         '                            cached.get(first) if cached is not None else None)'),
        ("                            shader.uniform_sampler('linePrimitives',records)",
         "                            shader.uniform_sampler('linePrimitives',records)\n"
         "                            shader.uniform_int('linePrimitiveBase', record_offsets[id(layer)]+first\n"
         "                                               if record_atlas is not None else 0)"),
    ))


def install(pencil,dll,stack,metrics):
    import gpu
    drawing=pencil('drawing')
    pack=dll.core_pack_layer
    pack.argtypes=[ct.POINTER(Layer),ct.c_int,ct.c_void_p]
    pack.restype=ct.c_int
    metrics.update(packed_batches=0,packed_rows=0,pack_seconds=0.)

    def texture(storage, *, optional=False):
        height, width, _ = storage.shape
        try:
            result = gpu.types.GPUTexture((width,height),format='RGBA32F',
                                          data=gpu.types.Buffer('FLOAT',storage.shape,storage))
        except (MemoryError, RuntimeError):
            if optional:
                return None
            raise
        result.filter_mode(False)
        return result

    def records(layer,alpha_ids,matrix,first,end,extra):
        start=perf_counter()
        count=end-first
        desc, retained = describe(layer, alpha_ids, np.ascontiguousarray(matrix[3], np.float32),
                                  first, end, extra)
        stride=8+len(extra)
        per_row=min(count,2048//stride)
        width,height=stride*per_row,(count+per_row-1)//per_row
        storage=np.zeros((height,width,4),np.float32)
        if pack(ct.byref(desc),count,storage.ctypes.data):
            raise ValueError('Native record pack rejected layer shape')
        metrics['pack_seconds']+=perf_counter()-start
        metrics['packed_batches']+=1
        metrics['packed_rows']+=count
        return texture(storage)
    stack.enter_context(patch.object(drawing,'_line_records',records))

    if environ.get('TOON_AUDIT_RASTER_FRAME') != '1':
        return

    pack_frame = dll.core_pack_raster_frame
    pack_frame.argtypes = [ct.POINTER(FrameLayer), ct.c_int, ct.c_int, ct.c_void_p]
    pack_frame.restype = ct.c_int
    metrics.update(raster_frame_uploads=0, raster_frame_rows=0, raster_frame_declines=0,
                   raster_frame_prepare_seconds=0., raster_frame_pack_seconds=0.,
                   raster_frame_upload_seconds=0., raster_frame_max_bytes=0,
                   live_record_reuses=0)
    # One main-thread slot across all areas, released with the owning
    # renderer. Only loan it to exactly the same 40-float live ABI.
    scratch = WeakKeyDictionary()

    def atlas(renderer, checked, alpha_by_layer, matrix):
        start = perf_counter()
        layers = [(layer, len(layer['projected'])) for layer, _ in checked if len(layer['projected'])]
        total = sum(count for _, count in layers)
        if not layers:
            return None, {}
        stride = 8 + len(renderer.line_fields)
        texture_limit = gpu.capabilities.max_texture_size_get()
        per_row = min(total, min(2048, texture_limit) // stride)
        if not per_row:
            return None, {}
        height = (total + per_row - 1) // per_row
        width = per_row * stride
        bytes_used = width * height * 16
        # Temporary textures stay inside one draw. Preserve streaming on
        # very large frames or graphics backends with smaller texture limits.
        budget = 48 if getattr(renderer,'live_strokes',False) else 32
        if (height > texture_limit or bytes_used > budget * 1024**2 or len(layers) > 4096
                or len({id(layer) for layer, _ in layers}) != len(layers)):
            metrics['raster_frame_declines'] += 1
            return None, {}
        offsets, records, retained = {}, [], []
        matrix_w = np.ascontiguousarray(matrix[3], np.float32)
        offset = 0
        components = {'VEC2': 2, 'VEC4': 4}
        try:
            for layer, count in layers:
                extra = renderer.extra_columns(layer, 0, count)
                if (len(extra) != len(renderer.line_fields) or
                    any(column.shape != (count, components[kind]) for column, (kind, _name) in
                        zip(extra, renderer.line_fields, strict=True))):
                    raise ValueError('Renderer field shape differs from the frame record layout')
                desc, inputs = describe(layer, alpha_by_layer[id(layer)], matrix_w, 0, count, extra)
                records.append(FrameLayer(desc, count))
                retained.append(inputs)
                offsets[id(layer)] = offset
                offset += count
            descriptors = (FrameLayer * len(records))(*records)
            reusable = (getattr(renderer, 'live_strokes', False) and
                        renderer.line_fields == (('VEC4','intervalClip'), ('VEC4','intervalBounds')))
            if reusable:
                # pack_row overwrites every field of both VEC4 extra
                # columns. Unused base slots 27 and 31 start zero and are
                # never written. Blank the unused end of the final row.
                buf = scratch.pop(renderer, None)
                if buf is None or buf.nbytes < bytes_used:
                    scratch.clear()
                    buf = None
                    capacity = (bytes_used + 1048575) // 1048576
                    buf = np.zeros(capacity*262144, np.float32)
                else:
                    metrics['live_record_reuses'] += 1
                storage = buf[:bytes_used//4].reshape(height,width,4)
                storage.reshape(-1)[total*stride*4:] = 0.
            else:
                storage = np.zeros((height, width, 4), np.float32)
        except MemoryError:
            metrics['raster_frame_declines'] += 1
            return None, {}
        packed_at = perf_counter()
        status = pack_frame(descriptors, len(descriptors), per_row * height, storage.ctypes.data)
        if status == -2:
            metrics['raster_frame_declines'] += 1
            return None, {}
        if status:
            raise ValueError(f'Native frame record pack failed ({status})')
        uploaded_at = perf_counter()
        image = texture(storage, optional=True)
        if reusable and image is not None:
            scratch.clear()
            scratch[renderer] = buf
        if image is None:
            metrics['raster_frame_declines'] += 1
            return None, {}
        metrics['raster_frame_prepare_seconds'] += packed_at-start
        metrics['raster_frame_pack_seconds'] += uploaded_at-packed_at
        metrics['raster_frame_upload_seconds'] += perf_counter()-uploaded_at
        metrics['raster_frame_uploads'] += 1
        metrics['raster_frame_rows'] += total
        metrics['raster_frame_max_bytes'] = max(metrics['raster_frame_max_bytes'], bytes_used)
        return image, offsets

    _rewrite_renderer(drawing, stack, atlas)

