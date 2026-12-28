# SPDX-License-Identifier: GPL-3.0-or-later
"""Owning-thread capture of object/library, collection ancestry and material IDs."""
import os
import bpy
from .selector_bindings import key
from .material_arrays import names_for_faces

def reference(block):
    block=block.original
    library=block.library
    path=None if library is None else os.path.normcase(os.path.realpath(bpy.path.abspath(library.filepath,library=library.parent)))
    return dict(name=block.name,library=path)


from json.encoder import encode_basestring as _quote_t


def _metadata_key_t(block):
    # reference() still resolves the original and library on every call.
    # The local case has two fixed keys and exactly one JSON string value.
    # Use JSON's own ensure_ascii=False encoder, including control escapes.
    ref = reference(block)
    name = ref['name']
    if ref['library'] is None and type(name) is str and 0 < len(name) <= 1024:
        return '{"library":null,"name":' + _quote_t(name) + '}'
    return key(ref)


class Context:
    def __init__(self):
        self.parents={collection:[] for collection in bpy.data.collections}
        for parent in bpy.data.collections:
            for child in parent.children:self.parents.setdefault(child,[]).append(parent)
    def slot_metadata(self,obj,materials,parent=None):
        objects=[obj.original]
        smear = bool(obj.original.get('toon_smear_generated'))
        original = obj.original.get('toon_smear_source_id') if smear else None
        if isinstance(original, bpy.types.Object):
            objects.append(original)
        if parent is not None and parent.original not in objects:objects.append(parent.original)
        collections=set()
        def visit(collection):
            if collection in collections or collection not in self.parents:return
            collections.add(collection)
            for ancestor in self.parents[collection]:visit(ancestor)
        for source in objects:
            for collection in source.users_collection:visit(collection)
        palette = []
        aliases = {}
        for material in materials:
            source = material.get('toon_smear_source_id') if smear and material else None
            selected = source if isinstance(source, bpy.types.Material) else material
            palette.append(_metadata_key_t(selected) if selected else '')
            if selected is not material:
                aliases[material.name] = selected.name
        metadata = dict(objects=[_metadata_key_t(source) for source in objects],
            collections=sorted(_metadata_key_t(collection) for collection in collections),
            materials=palette)
        if isinstance(original, bpy.types.Object):
            metadata['smear_source'] = original.name
            metadata['smear_slots'] = aliases
        return metadata

    def metadata(self,obj,materials,face_material,parent=None):
        row=self.slot_metadata(obj,materials,parent)
        row['materials']=names_for_faces(row['materials'], face_material, str, immutable=True)
        return row
