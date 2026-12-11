# SPDX-License-Identifier: GPL-3.0-or-later
"""Certify that the shared frame path receives clipped orthographic sources."""

from ...object_job.ortho_source.source_hooks import _OrthographicBlock


def accepts(camera, records):
    return (camera.get('kind') == 'ORTHO' and camera.get('clip_depth_policy') == 'signed_ortho_view'
            and all(type(block) is _OrthographicBlock for block in records.blocks))
