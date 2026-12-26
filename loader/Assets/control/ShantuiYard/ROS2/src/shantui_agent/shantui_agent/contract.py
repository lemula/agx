"""Approved map and variable-length mission contract. No model or ROS dependency."""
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


# Independent checks on *both* the prompt and the job file. A proposed load
# count, order or material cannot be taken on trust from the language model.
# Recognize only complete commands in the yard vocabulary: never discard an
# unknown word (third material, negation, destination override, etc.).
_COUNT = {"一": 1, "1": 1, "两": 2, "二": 2, "2": 2, "三": 3, "3": 3}
_TOKEN = re.compile(
    r"(?P<S01>碎石[子料]?|石头|石料|石子|石块|砾石|石)"
    r"|(?P<S02>干?[砂沙]子?)"
    r"|(?P<count>[零〇一二两三四五六七八九十百千万0-9]+斗)"
    r"|(?P<each>分别|各自(?=[铲运装])|各(?!自)|每种|每样|每类)"
    r"|(?P<alternate>交替|轮流|轮换|交错)"
    r"|(?P<free>顺序不限|顺序自定|(?:自行|自由)(?:安排|选择|决定)顺序)"
    r"|(?P<ordered>依次|按照|按|顺序|次序|然后|接着|最后|再|后|接下来)"
    r"|(?P<first>先|首先)"
    r"|(?P<skip>请|麻烦|帮我|给我|把|将|只|仅|的|物料|材料|完成|任务|作业|执行|进行|连续|"
    r"铲运|铲取|铲装|装载|运送|运输|运往|送往|送入|运入|倒入|放入|装入|卸入|倒进|放进|放到|"
    r"铲|装|运|送|到|至|进|对应|相应|匹配|它们|各自|料仓|料斗|料箱|中|里|和|以及|及|与|并|[，、。；：,;:！!])"
)
_PARK = re.compile(r"(?:(?:任务|作业)?(?:完成|结束)后|完成作业后|然后|最后|后|再|并)?(?:自动|自主)?"
                   r"(?:返回|回到|驶回|回)停车(?:点|位|区)(?:停车)?[。！!]*$")


def _tokens(text):
    """Keep every source, quantity and scheduling qualifier; reject unknown words."""
    if type(text) is not str or not 0 < len(text) <= MAX_INSTRUCTION:
        raise ValueError("请输入一条简短的中文铲运指令")
    line = _PARK.sub("", text.replace(" ", "").translate(str.maketrans("１２３", "123")))
    tokens, modes, suffix = [], set(), None
    pos = 0
    while pos < len(line):
        match = _TOKEN.match(line, pos)
        if not match:
            raise ValueError("只支持碎石和干砂。请明确每种物料的斗数、顺序并使用对应料仓")
        pos = match.end()
        kind = match.lastgroup
        if kind in BAYS:
            if suffix is None:
                tokens.append(kind)
            else:
                suffix.append(kind)
        elif kind == "count":
            if suffix is not None:
                raise ValueError("请给每次铲运分别指定物料和斗数")
            n = _COUNT.get(match[0][:-1])
            if not n:
                raise ValueError("每种物料限 1 至 3 斗，请分批作业")
            tokens.append(n)
        elif kind == "first" and any(t in BAYS for t in tokens):
            # A trailing "先砂后石" orders the counts already given.
            if suffix is not None:
                raise ValueError("作业顺序重复")
            suffix = []
        elif kind != "skip" and not (suffix is not None and kind == "ordered"):
            modes.add(kind)
    return tokens, modes, suffix


def _orders(text):
    """Return all material sequences consistent with a bounded Chinese task."""
    tokens, modes, suffix = _tokens(text)
    # "砂、石各两斗" or "分别铲一斗沙子和石头". A single
    # unqualified number with two materials is ambiguous and must be refused.
    materials = [t for t in tokens if t in BAYS]
    counts = [t for t in tokens if type(t) is int]
    if "each" in modes and len(counts) == 1 and len(materials) == len(set(materials)) == 2:
        groups = [(s, counts[0]) for s in materials]
    elif "each" in modes and len(materials) == len(counts) == 2 and tokens == materials + counts:
        # "石头和沙子分别铲一斗、两斗"
        groups = list(zip(materials, counts))
    else:
        if not counts or len(materials) != len(counts):
            raise ValueError("请给出每种物料的斗数，例如先铲一斗沙子，再铲两斗石头")
        groups = []
        for a, b in zip(tokens[::2], tokens[1::2]):
            if (a in BAYS) == (b in BAYS):
                raise ValueError("请将物料和斗数写在一起")
            groups.append((a, b) if a in BAYS else (b, a))

    sequence = tuple(s for s, n in groups for _ in range(n))
    if any(sequence.count(s) > len(OFFSETS) for s in BAYS):
        raise ValueError("每种物料累计不能超过三斗，每条入铲车道只可使用一次")
    repeated = len(groups) > len(set(materials))
    ordered = "first" in modes or "ordered" in modes or repeated
    if suffix is not None:
        if (not suffix or len(set(suffix)) != len(suffix)
                or not set(suffix).issubset(materials) or (ordered and suffix[0] != sequence[0])):
            raise ValueError("指定的先后顺序与物料清单冲突")
        if suffix[0] != sequence[0]:
            materials.reverse()
            sequence = sequence[::-1]
        ordered = True
    if ordered and "free" in modes:
        raise ValueError("作业顺序存在冲突")

    if "alternate" in modes:
        if len(set(materials)) != 2:
            raise ValueError("交替作业需要两种物料")
        starts = materials[:1] if ordered else materials
        options = set()
        for first in starts:
            second = next(s for s in BAYS if s != first)
            candidate = ((first, second) * len(OFFSETS))[:len(sequence)]
            if (candidate.count(first) == sequence.count(first) and
                    (not repeated or candidate == sequence)):
                options.add(candidate)
        if not options:
            raise ValueError("两种物料的斗数与交替顺序冲突")
        return options

    # Without a sequence preference the model may pick the first bay.
    # Explicit lists with repeated visits always preserve the listed order.
    return {sequence} if ordered else {sequence, sequence[::-1]}


def check_instruction(text):
    _orders(text)
    return text


def _keys(value, fields):
    if type(value) is not dict or value.keys() != set(fields):
        raise ValueError("Missing or unexpected plan fields")


def _resolve(instruction, selections):
    """Check the agent's choices without correcting, reordering or replacing them."""
    orders = _orders(instruction)
    if type(selections) is not list or not 1 <= len(selections) <= len(POINTS):
        raise ValueError("未生成有效任务，请检查物料、斗数和顺序")
    steps = []
    visited = {s: set() for s in BAYS}
    for choice in selections:
        _keys(choice, SELECTORS)
        source = choice["source"]
        if type(source) is not str or source not in BAYS or type(choice["lane_x"]) not in (float, int):
            raise ValueError("Unsupported source or lane")
        # Count passes per source, including non-adjacent visits. The first
        # cut always uses the middle, later cuts must use untouched sides.
        used = visited[source]
        point = next((p for p in POINTS if all(p[k] == choice[k] for k in SELECTORS)), None)
        if (point is None or point["lane_x"] in used or
                (not used and point != _station(source, OFFSETS[0]))):
            raise ValueError("料仓错误或入铲车道无效、重复")
        used.add(point["lane_x"])
        steps.append(point.copy())
    if tuple(s["source"] for s in steps) not in orders:
        raise ValueError("计划中的物料、斗数或顺序与指令不一致")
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
