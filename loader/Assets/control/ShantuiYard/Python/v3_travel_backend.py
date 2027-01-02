"""Dispatch opt-in test policies while preserving both prior protocol formats."""
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import v3_travel_runtime as base
from v3_travel_run import ROS, YARD, digest
from shantui_yard.v3_spread_actor import RUNTIME as SPREAD
from shantui_yard.v3_curve_actor import RUNTIME as CURVE

MODULE = ROS/'v3_spread_actor.py'
MODULES = {SPREAD: MODULE, CURVE: ROS/'v3_curve_actor.py'}


def actor_class(runtime):
    if runtime == CURVE:
        from shantui_yard.v3_curve_actor import TravelActor
        return TravelActor
    if runtime != SPREAD:
        return base.actor_class(runtime)
    from shantui_yard.v3_spread_actor import TravelActor
    return TravelActor


def recorder(runtime=SPREAD):
    data = (YARD/base.SHADOW).read_bytes()
    key = b'from .v3_rl_actor import TravelActor'
    if data.count(key) != 1:
        raise ValueError('Unknown recorder version')
    return data.replace(key, f'from .{MODULES[runtime].stem} import TravelActor'.encode())


def identity(runtime):
    if runtime not in MODULES:
        return base.identity(runtime)
    ref = base.identity(None)['code']
    code = ref.copy()
    code[str(base.SHADOW)] = sha256(recorder(runtime)).hexdigest()
    code[str(MODULES[runtime])] = digest(YARD/MODULES[runtime])
    return dict(runtime=runtime, reference_code=ref, code=code)


def installed(folder):
    files = list((folder/'ROS2/.install/shantui_yard/lib').glob(
        'python*/site-packages/shantui_yard/v3_shadow.py'))
    if len(files) != 1:
        raise ValueError('Need one ROS copy')
    return files[0].parent


def verify(folder, protocol):
    if protocol.get('runtime') not in MODULES:
        return base.verify(folder, protocol)
    target = identity(protocol['runtime'])
    if any(protocol.get(k) != v for k, v in target.items()):
        raise ValueError('Changed experimental policy version')
    actual = installed(folder)
    for name, expected in target['code'].items():
        file = Path(name)
        if digest(folder/file) != expected or (file.parent == ROS and digest(actual/file.name) != expected):
            raise ValueError('Changed project or ROS deployment '+name)


def replace(path, payload):
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(payload)
    os.chmod(tmp.name, 0o644)
    os.replace(tmp.name, path)


def restore(path, old, new):
    if path.is_symlink() or path.read_bytes() != new:
        raise ValueError('File changed outside the simulation '+str(path))
    replace(path, old)


@contextmanager
def configured(projects, runtime):
    """Set an explicit import only in isolated copies, then verify restoration."""
    if runtime not in MODULES:
        try:
            for p in projects:
                base.install(p, runtime)
            yield
        finally:
            if runtime:
                for p in projects:
                    base.install(p, None)
        return
    path = MODULES[runtime]
    old, new, module = (YARD/base.SHADOW).read_bytes(), recorder(runtime), (YARD/path).read_bytes()
    approved = []
    for p in projects:
        folder = (Path(p)/'Assets/control/ShantuiYard').resolve(strict=True)
        if folder == YARD.resolve() or folder.is_relative_to(YARD.resolve()):
            raise ValueError('A separate project copy is required')
        base.verify(folder, base.identity(None))
        for parent in (folder/ROS, installed(folder)):
            shadow, file = parent/base.SHADOW.name, parent/path.name
            if (not parent.resolve().is_relative_to(folder) or shadow.is_symlink() or file.is_symlink()
                    or shadow.read_bytes() != old or (file.exists() and file.read_bytes() != module)):
                raise ValueError('Unexpected isolated project files')
            approved.append((shadow, file))
    if len(set(p.resolve() for p, _ in approved)) != len(approved):
        raise ValueError('Duplicate simulation deployment')
    with ExitStack() as clean:
        for shadow, file in approved:
            if not file.exists():
                replace(file, module)
            replace(shadow, new)
            clean.callback(restore, shadow, old, new)
        for project in projects:
            verify(project/'Assets/control/ShantuiYard', identity(runtime))
        yield
    for project in projects:
        base.verify(project/'Assets/control/ShantuiYard', base.identity(None))
