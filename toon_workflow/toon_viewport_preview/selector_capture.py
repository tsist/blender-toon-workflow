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

class Context:
    def __init__(self):
        self.parents={collection:[] for collection in bpy.data.collections}
        for parent in bpy.data.collections:
            for child in parent.children:self.parents.setdefault(child,[]).append(parent)
    def metadata(self,obj,materials,face_material,parent=None):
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
            palette.append(key(reference(selected)) if selected else '')
            if selected is not material:
                aliases[material.name] = selected.name
        metadata = dict(objects=[key(reference(source)) for source in objects],
            collections=sorted(key(reference(collection)) for collection in collections),
            materials=names_for_faces(palette, face_material, str, immutable=True))
        if isinstance(original, bpy.types.Object):
            metadata['smear_source'] = original.name
            metadata['smear_slots'] = aliases
        return metadata
