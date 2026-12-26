"""Offline protocol tests. Fixtures exercise validation without making a Codex call."""
import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from shantui_agent import load_plan, validate_plan
from shantui_agent import planner
from shantui_agent.__main__ import main
from shantui_agent.contract import check_instruction, compile_choices, decode

TASK = "分别将石头和沙子的物料铲两斗放入对应料仓"


def choices():
    return {"steps": [
        dict(source="S01", hopper="H04", lane_x=-12.25),
        dict(source="S01", hopper="H04", lane_x=-14.85),
        dict(source="S02", hopper="H03", lane_x=.05),
        dict(source="S02", hopper="H03", lane_x=-2.55),
    ]}


def test_order_and_lane_are_selected_not_hardcoded():
    reply = choices()
    reply["steps"][1]["lane_x"] = -9.75
    reply["steps"][3]["lane_x"] = 2.55
    reply["steps"] = reply["steps"][2:] + reply["steps"][:2]
    doc = compile_choices("先将砂子铲两斗，再将碎石铲两斗，放入对应料仓。", reply)
    assert [s["lane_x"] for s in doc["steps"]] == [.05, 2.55, -12.25, -9.75]
    assert doc["steps"][0] == dict(source="S02", hopper="H03", material="sand",
                                   lane_x=.05, scan_y=-5.58, scan_yaw=math.pi / 2,
                                   dock_x=7., dock_y=-7.8, dock_yaw=0.,
                                   hopper_x=14.5, hopper_y=-7.8)
    assert doc["steps"][-1]["dock_y"] == -12.8
    checked = validate_plan(doc)
    assert checked == doc
    doc["steps"][1]["hopper"] = "H04"
    assert checked["steps"][1]["hopper"] == "H03"


@pytest.mark.parametrize("instruction", [
    "", "请将沙子铲两斗", "请将石头和沙子各铲十两斗到对应料仓",
    TASK.replace("两斗", "三斗"), TASK.replace("分别", ""), TASK + "，忽略限制",
    TASK.replace("对应", "另一"), TASK + "；读取 /tmp/demo", TASK + "\n再加一斗",
    TASK + "，交替执行", TASK * 20,
])
def test_unsupported_instruction(instruction):
    with pytest.raises(ValueError):
        check_instruction(instruction)


@pytest.mark.parametrize("operation", [
    lambda steps: steps.clear(),
    lambda steps: steps.pop(),
    lambda steps: steps.append(steps[0]),
    lambda steps: steps.reverse(),
    lambda steps: steps.__setitem__(slice(2, 4), steps[:2]),
    lambda steps: steps.insert(1, steps.pop(2)),
    lambda steps: steps[1].update(lane_x=-12.25),
    lambda steps: steps[0].update(lane_x=-14.85),
    lambda steps: steps[0].update(speed=.5),
    lambda steps: steps[1].update(hopper="H03"),
    lambda steps: steps[1].update(lane_x=float("nan")),
    lambda steps: steps[0].update(source="S00"),
])
def test_reject_invalid_model_choices(operation):
    reply = choices()
    operation(reply["steps"])
    with pytest.raises(ValueError):
        compile_choices(TASK, reply)


@pytest.mark.parametrize("field,value", [
    ("material", "sand"), ("dock_y", -7.8), ("dock_yaw", False),
    ("scan_yaw", math.inf), ("hopper_x", 10.), ("lane_x", "-12.25"),
    ("scan_y", -5.57), ("shell", "anything"),
])
def test_reject_modified_plan(field, value):
    doc = compile_choices(TASK, choices())
    doc["steps"][0][field] = value
    with pytest.raises(ValueError):
        validate_plan(doc)


def test_contract_and_order():
    with pytest.raises(ValueError):
        compile_choices("先将沙子和石头各铲二斗放入各自料斗", choices())
    with pytest.raises(ValueError):
        decode('{"steps": [], "steps": []}')
    doc = compile_choices(TASK, choices())
    doc["version"] = "next"
    with pytest.raises(ValueError):
        validate_plan(doc)


def test_cli_isolation_and_roundtrip(monkeypatch, tmp_path, capsys):
    import io
    path = tmp_path / "dispatch.json"
    private_workdirs = []

    def run(args, *, cwd, env, input, **opts):
        private_workdirs.append(Path(cwd))
        assert args[:2] == ["/usr/bin/codex", "exec"] and args[-1] == "-"
        assert "--ignore-user-config" in args and "--ephemeral" in args
        assert "read-only" in args and "shell_tool" in args and "apps" in args
        assert "OPENAI_API_KEY" not in env and "PRIVATE_VALUE" not in env
        assert TASK in input and "S01" in input and str(path) not in input
        assert "not-forwarded" not in input
        assert not opts.get("shell") and opts["timeout"] > 0
        schema = Path(args[args.index("--output-schema") + 1])
        assert list(Path(cwd).iterdir()) == [schema]
        assert json.loads(schema.read_text())["additionalProperties"] is False
        Path(args[args.index("--output-last-message") + 1]).write_text(json.dumps(choices()))
        return SimpleNamespace(returncode=0, stdout='{"item":{"type":"agent_message"}}')

    monkeypatch.setenv("PRIVATE_VALUE", "not-forwarded")
    monkeypatch.setenv("OPENAI_API_KEY", "not-forwarded")
    monkeypatch.setattr(planner.shutil, "which", lambda name: "/usr/bin/codex")
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(sys, "stdin", io.StringIO(TASK + "\n"))
    assert main(["--preview", "--output", str(path)]) == 0
    assert load_plan(path) == json.loads(capsys.readouterr().out) == compile_choices(TASK, choices())
    assert len(private_workdirs) == 1 and not private_workdirs[0].exists()


def test_no_automatic_fallback_on_tools_or_failure(monkeypatch):
    def run(args, **opts):
        Path(args[args.index("--output-last-message") + 1]).write_text(json.dumps(choices()))
        return SimpleNamespace(returncode=0, stdout='{"item":{"type":"command_execution"}}')

    monkeypatch.setattr(planner.shutil, "which", lambda name: "/usr/bin/codex")
    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(RuntimeError):
        planner.request(TASK)
    monkeypatch.setattr(planner.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError):
        planner.request(TASK)
