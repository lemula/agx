#!/usr/bin/env bash
# Run from a separate, licensed Unity project or audit an existing result folder offline.
set -eo pipefail
if [[ $# != 2 || ( "$1" != run && "$1" != audit ) ]]; then
    echo "usage: bash $0 {run|audit} OUTPUT_DIRECTORY" >&2
    exit 2
fi
py="$(cd "$(dirname "$0")" && pwd)"
yard="$(dirname "$py")"
project="$(cd "$yard/../../.." && pwd)"
out="$(realpath -m -- "$2")"
export PYTHONDONTWRITEBYTECODE=1
cases=(sand rock mixed)
materials=(sand gravel sand_1550 gravel_1550)
lanes=(center left right)
if [[ "$1" == run ]]; then
    unity="${UNITY:-$HOME/Unity/Hub/Editor/2022.3.62f3/Editor/Unity}"
    [[ -x "$unity" && -f "$project/ProjectSettings/ProjectVersion.txt" ]] || {
        echo "Check UNITY and project path" >&2
        exit 2
    }
    # Make a new directory non-recursively so no partial attempt can be overwritten.
    mkdir -- "$out"
    PYTHONPATH="$yard/ROS2/src/shantui_agent" /usr/bin/python3 - "$out" <<'PY'
import json
from pathlib import Path
import sys
from shantui_agent.contract import compile_choices, validate_plan
sand = dict(source="S02", hopper="H03", loads=1)
rock = dict(source="S01", hopper="H04", loads=1)
for key, title, groups in [("sand", "干砂铲1斗", [sand]), ("rock", "碎石铲1斗", [rock]),
                           ("mixed", "先干砂后碎石，各1斗", [sand, rock])]:
    plan = validate_plan(compile_choices(title, dict(groups=groups, alternate=False)))
    (Path(sys.argv[1]) / (key + ".json")).write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
PY
    unset YARD_SPAWN YARD_INITIAL_POSE YARD_BUILD YARD_CLIP YARD_PROBE YARD_CONTACT YARD_INDOOR
    export YARD_TRAFFIC=0 YARD_CAPTURE=0 YARD_SENSOR_SEED=1173 YARD_AGENT=off YARD_LOCALIZER=""
    export YARD_SIM_DOMAIN="${YARD_SIM_DOMAIN:-96}"
    run_trial() {
        echo "Running $YARD_OUTPUT"
        "$unity" -batchmode -noaudio -projectPath "$project" -executeMethod "ShantuiYard.Editor.$1.Run" \
            -logFile "$YARD_OUTPUT.log"
    }
    bash "$yard/ROS2/build.sh"
    (
        source "$yard/ROS2/env.sh"
        for name in "${cases[@]}"; do
            export YARD_DISPATCH_PLAN="$out/$name.json"
            for mode in ref trace; do
                export YARD_OUTPUT="$out/${mode}_$name"
                export YARD_V3_RECORD=0
                if [[ "$mode" == trace ]]; then export YARD_V3_RECORD=1; fi
                run_trial YardTrial
                grep -Fq 'Yard localization: original' "$YARD_OUTPUT.log"
            done
        done
    )
    unset YARD_V3_RECORD YARD_DISPATCH_PLAN
    for lane in "${lanes[@]}"; do
        for mat in "${materials[@]}"; do
            export YARD_V3_LANE="$lane" YARD_V3_MATERIAL="$mat" YARD_OUTPUT="$out/v3_${lane}_$mat"
            run_trial V3MaterialTrial
        done
    done
fi

cd "$out"
for name in "${cases[@]}"; do
    for mode in ref trace; do
        prefix="${mode}_$name"
        /usr/bin/python3 "$py/check_dispatch.py" "$prefix.csv" "$name.json" --output "$prefix.report.json"
    done
    /usr/bin/python3 "$py/v3_trace.py" "trace_$name" --baseline "ref_$name"
done
files=()
for lane in "${lanes[@]}"; do
    for mat in "${materials[@]}"; do
        files+=("v3_${lane}_$mat.csv")
    done
done
/usr/bin/python3 "$py/v3_response.py" "${files[@]}" --stop-tick 1040 --output response.json \
    --profiles profiles.csv --plot response.png
/usr/bin/python3 "$py/v3_response.py" "${files[@]}" --stop-tick 1040 --stations 501 --output response_501.json
/usr/bin/python3 "$py/v3_summary.py"
