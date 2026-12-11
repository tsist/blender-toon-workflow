import ast
from pathlib import Path

def replace(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old, new)

def recompile(module, name, replacements, extra=None):
    file_path = Path(module.__file__)
    source = file_path.read_text(encoding='utf8')
    node, = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == name]
    source = ast.get_source_segment(source, node)
    for old, new in replacements:
        source = replace(source, old, new)
    namespace = vars(module).copy() | (extra or {})
    exec(compile(source, f'<probe:{name}>', 'exec'), namespace)
    return namespace[name]
