"""Choose one authorized next bay between deliveries, outside the control loop."""
import json
import math

from . import planner
from .contract import BAYS, _orders, _tokens


def validated_flexible(instruction: str) -> bool:
    """Free initial ordering alone does not authorize mid-job rescheduling."""
    try:
        orders = _orders(instruction)
    except ValueError:
        return False
    _, modes, _ = _tokens(instruction)
    # _orders rejects a mix of free ordering and a fixed sequence or repeated bay.
    return len(orders) == 2 and "free" in modes and "alternate" not in modes


def _kg(value):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("Invalid mass in decision snapshot")
    return round(value, 2)


def choose(snapshot: dict) -> str:
    """Only forward scheduling evidence. The executor owns all motion decisions."""
    choices = snapshot["choices"]
    if (type(choices) not in (list, tuple) or not choices
            or any(type(s) is not str or s not in BAYS for s in choices)
            or len(set(choices)) != len(choices)):
        raise ValueError("Invalid next bay candidates")
    if len(choices) == 1:
        return choices[0]

    options = []
    for source in choices:
        hopper = BAYS[source][3]
        remaining = snapshot["remaining"][source]
        if type(remaining) is not int or remaining <= 0:
            raise ValueError("Candidate without remaining work")
        options.append(dict(source=source, hopper=hopper, remaining=remaining,
                            kg=_kg(snapshot["hoppers"][hopper]["kg"])))
    last = snapshot["last"]
    if last is not None:
        if type(last["source"]) is not str or last["source"] not in BAYS:
            raise ValueError("Invalid receipt source")
        last = dict(source=last["source"], gain_kg=_kg(last["gain_kg"]))
        if last["gain_kg"] <= 0:
            raise ValueError("Invalid receipt mass")
    message = (
        "用户允许调整剩余任务的作业顺序。仅从 options 中选择下一斗的取料舱 source。"
        "remaining 是剩余斗数，kg 是对应料仓的当前秤重，已包含上次卸料回执 last 的净增。"
        "优先给秤重最低的料仓补料，仓重相近时优先选择预览顺序中的第一项 options[0]。"
        "仅输出指定结构，不得使用工具或访问文件。\n"
        + json.dumps(dict(options=options, last=last), allow_nan=False)
    )
    schema = {
        "type": "object",
        "properties": {"source": {"type": "string", "enum": list(choices)}},
        "required": ["source"],
        "additionalProperties": False,
    }
    reply = planner.query(message, schema, timeout=30)
    if type(reply) is not dict or set(reply) != {"source"} or reply["source"] not in choices:
        raise ValueError("Model must select exactly one authorized bay")
    return reply["source"]
