"""An opt-in lift-feature build for disposable batch projects only.

The original project, imports, checkpoints and protocol hashes stay intact.
Both builds are identified by their complete source digests. The only
recorder change in the experimental build is the static actor import.
"""
from hashlib import sha256
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from v3_travel_run import CODE, ROS, YARD, digest, source

LIFT = 'lift-fir-v1'
MODULE = ROS/'v3_lift_actor.py'
SHADOW = ROS/'v3_shadow.py'


def actor_class(runtime):
    if runtime == LIFT:
        from shantui_yard.v3_lift_actor import TravelActor
    elif runtime is None:
        from shantui_yard.v3_rl_actor import TravelActor
    else:
        raise ValueError('Unknown policy runtime')
    return TravelActor


def recorder():
    data = (YARD/SHADOW).read_bytes()
    key = b'from .v3_rl_actor import TravelActor'
    if data.count(key) != 1:
        raise ValueError('Unknown base recorder')
    return data.replace(key, b'from .v3_lift_actor import TravelActor')


def identity(runtime):
    old = source(YARD)
    if runtime is None:
        return dict(code=old)
    if runtime != LIFT:
        raise ValueError('Unknown policy runtime')
    code = old.copy()
    code[str(SHADOW)] = sha256(recorder()).hexdigest()
    code[str(MODULE)] = digest(YARD/MODULE)
    return dict(runtime=runtime, reference_code=old, code=code)


def verify(folder, protocol):
    """Check original, experimental and installed files before editor start."""
    runtime = protocol.get('runtime')
    expected = identity(runtime)
    if any(protocol.get(k) != v for k, v in expected.items()):
        raise ValueError('Wrong recorder or deployment version')
    if not runtime and ('runtime' in protocol or 'reference_code' in protocol):
        raise ValueError('Ambiguous runtime metadata')
    for name, value in expected['code'].items():
        file = Path(name)
        if digest(folder/file) != value:
            raise ValueError('Unexpected project source '+name)
        if file.parent == ROS:
            matches = list((folder/'ROS2/.install/shantui_yard/lib').glob(
                'python*/site-packages/shantui_yard/'+file.name))
            if len(matches) != 1 or digest(matches[0]) != value:
                raise ValueError('Stale ROS installation '+str(file))


def install(project, runtime):
    """Prepare only an explicitly supplied copy. Never change unknown files."""
    folder = (Path(project)/'Assets/control/ShantuiYard').resolve(strict=True)
    if folder == YARD.resolve() or folder.is_relative_to(YARD.resolve()):
        raise ValueError('A separate project copy is required')
    target = identity(runtime)
    for file in CODE:
        if file != SHADOW and digest(folder/file) != target['code'][str(file)]:
            raise ValueError('Stale test project '+str(file))
    matches = list((folder/'ROS2/.install/shantui_yard/lib').glob(
        'python*/site-packages/shantui_yard/v3_shadow.py'))
    if len(matches) != 1:
        raise ValueError('A built ROS package is required')
    old, new = (YARD/SHADOW).read_bytes(), recorder()
    module = (YARD/MODULE).read_bytes()
    planned = []
    for parent in (folder/ROS, matches[0].parent):
        if not parent.resolve().is_relative_to(folder):
            raise ValueError('Source outside the isolated project')
        for file, content in ((MODULE, module), (SHADOW, new if runtime else old)):
            path = parent/file.name
            if path.is_symlink() or (path.exists() and path.read_bytes() not in
                                     ((old, new) if file == SHADOW else (module,))):
                raise ValueError('Unrecognized ROS source '+str(path))
            if file == SHADOW and not path.is_file():
                raise ValueError('Missing recorder')
            if file != MODULE or runtime:
                planned.append((path, content))
    for path, content in planned:
        if path.is_file() and path.read_bytes() == content:
            continue
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(content)
        os.chmod(tmp.name, 0o644)
        os.replace(tmp.name, path)
    verify(folder, target)
