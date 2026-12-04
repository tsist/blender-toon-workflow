# SPDX-License-Identifier: GPL-3.0-or-later
"""Resolve an author's small ordered palette once per Layer."""

import ctypes as ct
from inspect import getsource
from textwrap import dedent
from time import perf_counter
from unittest.mock import patch

import numpy as np

from ..viewport.cancel_request.ticket import native_cancel_address


I, P = ct.c_int64, ct.c_void_p


class PolicyInput(ct.Structure):
    _fields_ = [(name,P) for name in ('supports','index','mesh','categories','widths','alphas')]
    _fields_ += [(name,I) for name in ('rows','stride','support_bytes')]


class PolicyOutput(ct.Structure):
    _fields_ = [(name,P) for name in ('palette','policy','disabled','colors','ids','widths','alphas')]


Resolver = ct.CFUNCTYPE(ct.c_int,ct.POINTER(ct.c_int32),I)


def column(value, shape, dtypes):
    return (type(value) is np.ndarray and value.shape==shape and value.dtype in dtypes
            and value.flags.c_contiguous and value.flags.aligned and value.dtype.isnative)


def address(array):
    return array.ctypes.data if array is not None else None


def install(pencil,dll,stack,metrics,cancel_address):
    functions = pencil('line_functions')
    export = dll.toon_layer_material_policy
    export.argtypes = [ct.POINTER(PolicyInput),ct.POINTER(PolicyOutput),Resolver,P,ct.POINTER(I)]
    export.restype = ct.c_int
    cancelled = pencil('phase_jobs').PhaseCancelled
    metrics.update(layer_policy_jobs=0,layer_policy_rows=0,layer_policy_classes=0,layer_policy_seconds=0.)

    def apply(layer,supports,index,rgb,ids,disabled,decide,checkpoint):
        count = len(layer['world'])
        if not 0 < count <= 2_000_000 or not column(index.tags,(index.stride,),('int32',)):
            return False
        mesh, bits = layer.get('source_mesh_indices'),layer.get('category_bits')
        if (not column(supports,(count,2),('float32','float64'))
                or not column(layer['widths'],(count,2),('float32',))
                or not column(layer['alphas'],(count,2),('float32',))
                or mesh is not None and not column(mesh,(count,),('int32',))
                or bits is not None and not column(bits,(count,),('uint16',))
                or not column(rgb,(count,3),('float32',)) or not column(ids,(count,),('float32',))
                or not column(disabled,(count,),('bool',))):
            return False
        if checkpoint is not None:
            checkpoint()
        colors = np.empty((count,2,3),np.float32)
        policy = np.empty_like(ids)
        widths = np.empty_like(layer['widths'])
        alphas = np.empty_like(layer['alphas'])
        source = PolicyInput(*map(address,(supports,index.tags,mesh,bits,layer['widths'],layer['alphas'])),
                             count,index.stride,supports.itemsize)
        output = PolicyOutput(*map(address,(rgb,ids,disabled,colors,policy,widths,alphas)))
        exceptions = []

        @Resolver
        def resolve(rows,size):
            try:
                for j in range(size):
                    if not j % 256 and checkpoint is not None:
                        checkpoint()
                    i=rows[j]
                    decide(i,supports[i])
                return 1
            except BaseException as exc:
                exceptions.append(exc)
                return 0

        classes=I()
        begin=perf_counter()
        rc=export(ct.byref(source),ct.byref(output),resolve,native_cancel_address(cancel_address),ct.byref(classes))
        metrics['layer_policy_seconds'] += perf_counter()-begin
        if exceptions:
            raise exceptions[0]
        if rc==-7:
            raise cancelled('Cancelled author material policy')
        if rc:
            # Validation and allocation finish before the author callback.
            return False
        layer.update(widths=widths,alphas=alphas,rgb_endpoints=colors,line_function_policy=policy)
        metrics['layer_policy_jobs']+=1
        metrics['layer_policy_rows']+=count
        metrics['layer_policy_classes']+=classes.value
        return True

    source=dedent(getsource(functions.apply))
    anchor="        supports = layer['supports']\n"
    if source.count(anchor)!=1:
        raise RuntimeError('Material policy ownership boundary changed')
    source=source.replace(anchor,anchor+
        '        if _native_layer_policy(layer,supports,index,rgb,ids,disabled,decide,checkpoint):\n'
        '            continue\n')
    stack.enter_context(patch.object(functions,'_native_layer_policy',apply,create=True))
    namespace={}
    exec(compile(source,'<native layer material policy>','exec'),vars(functions),namespace)
    stack.enter_context(patch.object(functions,'apply',namespace['apply']))
