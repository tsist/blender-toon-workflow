# SPDX-License-Identifier: GPL-3.0-or-later
"""Release detached geometry held by existing render callers."""

def close_geometry(geometry, *, retained_owner=None):
    if geometry is None:
        return
    owner = getattr(geometry,"object_parent_owner",None)
    if owner is not None:
        if owner is not retained_owner:
            owner.close()
        geometry.object_parent_owner = None


def enabled():
    return False


def owner_for(geometry):
    close_geometry(geometry)
    return None
