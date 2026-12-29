#!/usr/bin/env bash
# Use a licensed, idle Unity project for "run". "audit" is Python-only.
set -eo pipefail
if [[ $# != 2 || ! "$1" =~ ^(run|audit|bc-run|bc-audit|extra-run|extra-audit|short-run|short-audit)$ ]]; then
    echo "usage: bash $0 {run|audit|bc-run|bc-audit|extra-run|extra-audit|short-run|short-audit} OUTPUT_DIRECTORY" >&2
    exit 2
fi
py="$(cd "$(dirname "$0")" && pwd)"
out="$(realpath -m -- "$2")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python_cmd=/usr/bin/python3
if [[ "$1" == short-* ]]; then
    if [[ "$1" == short-run ]]; then
        ulimit -c 0
        test -f "$out/bc/actor.npz" || { echo "Run bc-run first" >&2; exit 2; }
        bash "$py/../ROS2/build.sh"
        "$python_cmd" "$py/v3_short_check.py" "$out" --prepare --trials a{1..8} {t,b,z}{1..6}
        "$python_cmd" "$py/v3_short_fit.py" "$out"
        "$python_cmd" "$py/v3_short_check.py" "$out" --trials {r,w}{1..6}
        (
            source "$py/../ROS2/env.sh"
            "$python_cmd" "$py/v3_recovery.py" "$out" --labels
        )
        "$python_cmd" "$py/v3_short_check.py" "$out" --trials {s,u,v,h,c,g,k,j,l,m,n,p}{1..6}
    fi
    "$python_cmd" "$py/v3_short_check.py" "$out" --audit
    exit 0
fi
if [[ "$1" == extra-* ]]; then
    flags=()
    if [[ "$1" == extra-run ]]; then
        ulimit -c 0
        bash "$py/../ROS2/build.sh"
        for level in 0 200 400 600; do
            "$python_cmd" "$py/v3_collect.py" "$out/ballast/$level" --prepare \
                --ballast-kg "$level" --trials e11 e12 e13
        done
        flags+=(--train)
    fi
    "$python_cmd" "$py/v3_ballast.py" "$out"
    "$python_cmd" "$py/v3_ablate.py" "$out" "${flags[@]}"
    exit 0
fi
if [[ "$1" == bc-* ]]; then
    if [[ "$1" == bc-run ]]; then
        ulimit -c 0
        bash "$py/../ROS2/build.sh"
        "$python_cmd" "$py/v3_bc.py" "$out" "$out/bc"
        "$python_cmd" "$py/v3_collect.py" "$out/bc_shadow" --prepare --shadow "$out/nominal.json" \
            --bc "$out/bc/actor.npz" --trials p07a p08b p09b
        "$python_cmd" "$py/v3_collect.py" "$out/verification" --prepare --shadow "$out/nominal.json" \
            --bc "$out/bc/actor.npz" --trials p{15,16}{a,b}
    fi
    "$python_cmd" "$py/v3_check_bc.py" "$out" --shadows p07a p08b p09b --additional p{15,16}{a,b}
    exit 0
fi
if [[ "$1" == run ]]; then
    ulimit -c 0
    mkdir -- "$out"
    bash "$py/../ROS2/build.sh"
    "$python_cmd" "$py/v3_collect.py" "$out" --prepare
    "$python_cmd" "$py/v3_collect.py" "$out" --trials e{00..13} d{11,12}t{05,10}
    "$python_cmd" "$py/v3_calibrate.py" "$out"
    "$python_cmd" "$py/v3_collect.py" "$out" --trials p{01..10}{a,b}
    "$python_cmd" "$py/v3_collect.py" "$out/shadow" --prepare --native --shadow "$out/nominal.json" \
        --trials p{01,02}{a,b} p09b
fi
"$python_cmd" "$py/v3_validate.py" "$out" --shadows p{01,02}{a,b} p09b
"$python_cmd" "$py/v3_findings.py" "$out"
"$python_cmd" "$py/v3_fields.py" "$out"
