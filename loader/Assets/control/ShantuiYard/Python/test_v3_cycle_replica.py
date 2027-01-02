import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import v3_cycle_replica as r
from v3_cycle_run import BRIDGE, CONTROL, ROS, YARD


class ReplicaRegistrationTests(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.p = Path(self.tmp.name).resolve()
        self.y = self.p/'Assets/control/ShantuiYard'
        self.inst = self.y/'ROS2/.install/shantui_yard/lib/python3/site-packages/shantui_yard'
        self.marker = self.p/'Library/v3installed-v3_cycle_actor.py.sha256'
        self.marker.parent.mkdir()
        (self.p/'ProjectSettings').mkdir()
        (self.p/'ProjectSettings/ProjectVersion.txt').touch()
        self.inst.mkdir(parents=True)
        for file in CONTROL:
            x = self.y/file
            x.parent.mkdir(parents=True,exist_ok=True)
            x.write_bytes((YARD/file).read_bytes())
            if file.parent==ROS:
                (self.inst/file.name).write_bytes(x.read_bytes())

    def run_check(self,write=True):
        with contextlib.redirect_stdout(io.StringIO()):
            r.prepare([self.p],write)

    def test_fresh_colcon_copy_is_not_silently_enrolled(self):
        self.run_check(False)
        self.assertFalse(self.marker.exists())
        self.run_check()
        self.assertEqual(self.marker.read_text(),r.digest(YARD/r.ACTOR))
        before = self.marker.stat()
        self.run_check()
        self.assertEqual(before.st_mtime_ns,self.marker.stat().st_mtime_ns)
        self.assertEqual((self.inst/r.ACTOR.name).read_bytes(),(YARD/r.ACTOR).read_bytes())

    def test_refuse_changed_module_or_bridge(self):
        for name in (BRIDGE.name,r.ACTOR.name):
            x = self.inst/name
            old = x.read_bytes()
            x.write_bytes(old+b' ')
            with self.assertRaises(ValueError):
                self.run_check()
            self.assertFalse(self.marker.exists())
            x.write_bytes(old)

    def test_refuse_foreign_marker_or_link(self):
        self.marker.write_text('different')
        with self.assertRaises(ValueError):
            self.run_check()
        self.assertEqual(self.marker.read_text(),'different')
        self.marker.unlink()
        self.marker.symlink_to(self.p/'untrusted')
        with self.assertRaises(ValueError):
            self.run_check()
        self.assertFalse((self.p/'untrusted').exists())

    def test_refuse_running_or_original_project(self):
        (self.p/'Temp').mkdir()
        (self.p/'Temp/UnityLockfile').touch()
        with self.assertRaises(ValueError):
            self.run_check()
        with self.assertRaises(ValueError):
            r.prepare([YARD.parents[2]],True)
        self.assertFalse(self.marker.exists())
