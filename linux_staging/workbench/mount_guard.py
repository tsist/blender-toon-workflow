"""Read only the private, immutable Linux workbench payload."""
import hashlib
import os
from pathlib import Path
import stat

ANCHOR = Path("/home/toon")
PACKAGE = ANCHOR / "blender/extensions/user_default/toon_workflow"


def ro_mount(root):
    root=Path(root)
    if root != PACKAGE or root.resolve(strict=True) != PACKAGE:
        raise RuntimeError("noncanonical protected Toon mount")
    rows=[]
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        a,b=line.split(' - ',1)
        rows.append((a.split(),b.split()))
    match=[(a,b) for a,b in rows if a[4]==str(root)]
    if len(match)!=1:
        raise RuntimeError("expected dedicated Toon mount")
    a,b=match[0]
    if a[3]!='/' or b[0]!='tmpfs' or not {'ro','nosuid','nodev'}<=set(a[5].split(',')):
        raise RuntimeError("not the private read-only Toon payload")
    if any(row[0][2]==a[2] and row[0][0]!=a[0] for row in rows):
        raise RuntimeError("same Toon filesystem has an alias")
    if any(x[4].startswith(str(root)+'/') for x,_ in rows):
        raise RuntimeError("nested mount inside Toon payload")
    parents = [root, *[p for p in root.parents if p.is_relative_to(ANCHOR)]]
    if not all(os.statvfs(p).f_flag & os.ST_RDONLY for p in parents):
        raise RuntimeError("writable ancestor inside the protected Toon home")
    home_mount = [a for a,b in rows if a[4] == str(ANCHOR) and b[0] == 'tmpfs']
    if (len(home_mount)!=1 or not {'ro','nosuid','nodev'}<=set(home_mount[0][5].split(','))
            or any(a[2]==home_mount[0][2] and a[0]!=home_mount[0][0] for a,_ in rows)):
        raise RuntimeError("protected Toon home must be an unaliased private read-only mount")
    st=root.stat()
    if f'{os.major(st.st_dev)}:{os.minor(st.st_dev)}'!=a[2]:
        raise RuntimeError("Toon mount identity mismatch")
    caps=next((v for k,v in (s.split(':',1) for s in Path('/proc/self/status').read_text().splitlines() if ':' in s) if k=='CapEff'),None)
    if caps is None or int(caps.strip(),16) & (1 << 21):
        raise RuntimeError("mount administration not allowed while consuming Toon payload")
    if not (os.statvfs(root).f_flag & os.ST_RDONLY):
        raise RuntimeError("Toon payload isn't read-only")
    return root, st.st_dev


_ROOT=None
class MountFileGuard:
    def __init__(self,path):
        global _ROOT
        path=Path(path)
        if _ROOT is None:
            _ROOT=ro_mount(Path(__file__).parent)
        root,dev,*_= _ROOT
        if not path.is_relative_to(root) or path.resolve(strict=True)!=path:
            raise RuntimeError("Toon guard path escaped root")
        fd=os.open(path,os.O_RDONLY|os.O_CLOEXEC|os.O_NOFOLLOW)
        try:
            s=os.fstat(fd)
            if not stat.S_ISREG(s.st_mode) or s.st_dev!=dev or s.st_nlink!=1 or not (os.fstatvfs(fd).f_flag & os.ST_RDONLY):
                raise RuntimeError("Toon resource not an ordinary mounted read-only file")
            self._stream=os.fdopen(fd,'rb')
            self.size=s.st_size
        except BaseException:
            os.close(fd)
            raise
    def __enter__(self): return self
    def __exit__(self,*args): self._stream.close()
    def chunks(self,checkpoint=lambda:None):
        self._stream.seek(0)
        while True:
            checkpoint()
            data=self._stream.read(1024*1024)
            if not data:
                return
            yield data
    def sha256(self,checkpoint=lambda:None):
        h=hashlib.sha256()
        for data in self.chunks(checkpoint): h.update(data)
        return h.hexdigest()
