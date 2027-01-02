"""Verify an idle parent installation before the conditional steering supplement.

A clean colcon build may already have installed every experiment module.
In that case v3_cycle_run does not write its normal installation marker.
Explicit --register allows an exact, fully verified replica to be used for
temporary replacement. Never overwrite an existing receipt or controller.
"""
import argparse
from pathlib import Path

from v3_cycle_run import ROS, YARD, digest, fresh, identity, verify

ACTOR = ROS/'v3_cycle_actor.py'


def inspect(project, expected):
    project = project.resolve(strict=True)
    _,installed = fresh(project)
    library = project/'Library'
    marker = library/('v3installed-'+ACTOR.name+'.sha256')
    actor = installed/ACTOR.name
    key = expected['source'][str(ACTOR)]
    if (not library.is_dir() or library.resolve()!=library or marker.is_symlink() or
            not actor.is_file() or actor.is_symlink() or actor.resolve()!=actor
            or digest(actor)!=key or actor.samefile(YARD/ACTOR)):
        raise ValueError('Require a separate, matching installed actor in a disposable replica')
    if marker.exists() and (not marker.is_file() or marker.read_text()!=key):
        raise ValueError('Conflicting replica receipt')
    verify(project,expected,cycle=False)
    return marker,key


def prepare(projects,register=False):
    group = [p.resolve(strict=True)for p in projects]
    if not group or len(set(group))!=len(group):
        raise ValueError('Provide distinct simulation copies')
    expected = identity()
    # Check every copy before creating any new receipt.
    for p in group:
        inspect(p,expected)
    for p in group:
        marker,key = inspect(p,expected)
        if register and not marker.exists():
            with marker.open('x',encoding='ascii') as out:
                out.write(key)
        print(p.name,'registered' if marker.exists() else 'verified, no local marker',key[:16])


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('projects',nargs='+',type=Path)
    cli.add_argument('--register',action='store_true')
    opt = cli.parse_args()
    prepare(opt.projects,opt.register)
