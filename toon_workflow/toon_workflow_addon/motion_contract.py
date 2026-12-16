# SPDX-License-Identifier: GPL-3.0-or-later
"""Request contract shared by the standard-library CLI and the Blender worker."""
from . import motion_style as style

ART_FIELDS={'preset','mix','patch'}
FIELDS={
    'inspect':set(),
    'analyze':{'options'},
    'precompute':{'options','refresh'},
    'apply':ART_FIELDS|{'options','refresh'},
    'preview':{'frames','compare','source_only','options'},
    'enable':set(),'disable':set(),'clear':set(),
    'save_preset':ART_FIELDS|{'name'},
    'export_preset':ART_FIELDS|{'name','path'},
    'import_preset':{'path','name'},
}
READ_ONLY={'inspect','analyze','preview','export_preset'}


def check_request(request):
    if type(request) is not dict or type(request.get('operation')) is not str or request['operation'] not in FIELDS:
        raise ValueError('请选择支持的二维拖影操作')
    op=request['operation']
    unknown=set(request)-FIELDS[op]-{'operation'}
    if unknown:
        raise ValueError('当前操作不接受 '+', '.join(sorted(unknown)))
    for key in ('refresh','compare','source_only'):
        if key in request and type(request[key]) is not bool:
            raise ValueError('需要布尔值 '+key)
    if op=='preview':
        if request.get('source_only') and request.get('compare'):
            raise ValueError('只输出原片时无需同时比较')
        if not request.get('source_only') and 'options' in request:
            raise ValueError('效果审片沿用已应用的镜头。只输出原片可单独指定 options')
    if op in ('export_preset','save_preset'):
        style.check_name(request.get('name'))
    if op in ('export_preset','import_preset') and (type(request.get('path')) is not str or not request['path']):
        raise ValueError('请指定预设 JSON 绝对路径')
    return op
