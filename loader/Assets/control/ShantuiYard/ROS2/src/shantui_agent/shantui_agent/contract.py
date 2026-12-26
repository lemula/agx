"""Approved map and four-cycle mission contract. No model or ROS dependency."""
import json
import math
from pathlib import Path
import re

VERSION = "shantui-yard-v1"
# Map frame (x, y) = (Unity X, Unity Z), metres. Angles in radians.
BAYS = {
    "S01": ("stone", "石头", -12.3, "H04", -12.8),
    "S02": ("sand", "沙子", 0., "H03", -7.8),
}
OFFSETS = (.05, -2.55, 2.55)
MAX_INSTRUCTION = 160
SELECTORS = ("source", "hopper", "lane_x")


def _station(source, offset):
    material, _, x, hopper, y = BAYS[source]
    return dict(source=source, hopper=hopper, material=material,
                lane_x=round(x + offset, 2), scan_y=-5.58, scan_yaw=math.pi/2,
                dock_x=7., dock_y=y, dock_yaw=0., hopper_x=14.5, hopper_y=y)


POINTS = tuple(_station(s, d) for s in BAYS for d in OFFSETS)


def check_instruction(text):
    """Reject unsupported scopes before invoking a model or accepting its plan."""
    if (type(text) is not str or not 0 < len(text) <= MAX_INSTRUCTION or
            not re.fullmatch(r"[一-龥 0-9，、。；：,;:！!]+", text)):
        raise ValueError("Expected one short Chinese yard instruction")
    line = text.replace(" ", "")
    counts = re.findall(r"[零〇一二两三四五六七八九十百千万0-9]+", line)
    if (not re.search("石头|碎石|石料|石子|石块", line) or not re.search("[沙砂]", line)
            or not 1 <= len(counts) <= 2 or any(n not in ("2", "二", "两") for n in counts)
            or len(re.findall(r"(?:2|二|两)斗", line)) != len(counts)
            or (len(counts) == 1 and not re.search("分别|各|每种|每样", line))
            or not re.search("对应|各自|相应|匹配", line)
            or not re.search("料仓|料斗|料箱", line)
            or re.search("不要|禁止|忽略|取消|停止|跳过|交替|混合|混装|交叉|绕过|调换", line)):
        raise ValueError("Only two consecutive loads each of stone and sand to matching hoppers are supported")
    return text


def _keys(value, fields):
    if type(value) is not dict or value.keys() != set(fields):
        raise ValueError("Missing or unexpected plan fields")


def _resolve(instruction, selections):
    """Check the agent's choices without correcting, reordering or replacing them."""
    check_instruction(instruction)
    if type(selections) is not list or len(selections) != 4:
        raise ValueError("Expected exactly four loads")
    steps = []
    for i, choice in enumerate(selections):
        _keys(choice, SELECTORS)
        source = choice["source"]
        if type(source) is not str or source not in BAYS or type(choice["lane_x"]) not in (float, int):
            raise ValueError("Unsupported source or lane")
        if i % 2 and source != steps[-1]["source"]:
            raise ValueError("Each material must be loaded twice in succession")
        if i == 2 and source == steps[0]["source"]:
            raise ValueError("Both materials are required")
        allowed = OFFSETS[1:] if i % 2 else OFFSETS[:1]
        for offset in allowed:
            point = _station(source, offset)
            if all(point[k] == choice[k] for k in SELECTORS):
                steps.append(point)
                break
        else:
            raise ValueError("Invalid hopper, entry lane or pass order")
    # An explicit first material takes priority over the default free order.
    if "先" in instruction:
        first = re.search("[石砂沙]", instruction.split("先", 1)[1])
        if first is None or steps[0]["source"] != ("S01" if first[0] == "石" else "S02"):
            raise ValueError("Plan does not respect requested order")
    return dict(version=VERSION, instruction=instruction, steps=steps)


def compile_choices(instruction, reply):
    """Expand only validated symbolic skill arguments into station coordinates."""
    _keys(reply, ("steps",))
    return _resolve(instruction, reply["steps"])


def validate_plan(document: dict) -> dict:
    """Validate a single in-memory snapshot and return a detached canonical copy."""
    _keys(document, ("version", "instruction", "steps"))
    if document["version"] != VERSION or type(document["steps"]) is not list:
        raise ValueError("Unexpected yard version or steps")
    selections = []
    for step in document["steps"]:
        _keys(step, POINTS[0])
        selections.append({k: step[k] for k in SELECTORS})
    approved = _resolve(document["instruction"], selections)
    for step, expected in zip(document["steps"], approved["steps"]):
        for key, value in expected.items():
            if (type(value) is float and type(step[key]) not in (int, float)) or step[key] != value:
                raise ValueError(f"Invalid station field {key}")
    return approved


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return obj


def decode(text):
    if not 0 < len(text) <= 16384:
        raise ValueError("Invalid plan length")
    return json.loads(text, object_pairs_hook=_unique)


def load_plan(path):
    with Path(path).open(encoding="utf-8") as stream:
        return validate_plan(decode(stream.read(16385)))
