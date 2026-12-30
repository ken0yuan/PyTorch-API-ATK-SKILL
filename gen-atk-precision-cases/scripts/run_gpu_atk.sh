#!/usr/bin/env bash
# Linux / Bash / ATK 26.12.25. 每次调用只接收一个 API 的原生 JSON。
set -euo pipefail
usage() {
  echo 'DC_IDS=ID[,ID...] bash scripts/run_gpu_atk.sh --case FILE.json [--memory-id auto|ID[,ID...] | --no-memory]' >&2
  exit 2
}
[[ ${1:-} == --case && -f ${2:-} ]] || usage
src=$2
shift 2
mem=auto
case ${1:-} in
  --memory-id) [[ $# == 2 && $2 =~ ^(auto|[0-9]+(,[0-9]+)*)$ ]] || usage; mem=$2 ;;
  --no-memory) [[ $# == 1 ]] || usage; mem=none ;;
  '') ;;
  *) usage ;;
esac
assets=$(cd "$(dirname "$0")/../assets" && pwd)
file=$(basename "$src")
[[ $file =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*\.json$ ]] || usage
run=$(mktemp -d "$PWD/${file%.json}-gpu-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
mkdir "$run"/{cases,config,logs,offline,raw}
cp "$src" "$run/cases/$file"
cp "$assets"/gpu_{save,dc,memory}.yaml "$run/config/"
cd "$run"
printf 'task\tstatus\n' > status.tsv

# 结果不完整时保留已取得的文件，归档名标为 incomplete。
archive() {
  rc=$?
  trap - EXIT
  suffix=complete
  if (( rc != 0 )); then suffix=incomplete; fi
  target="$run-$suffix.tar.gz"
  tar -czf "$target.part" cases config logs offline status.tsv
  mv "$target.part" "$target"
  printf '%s\n' "$target"
  exit "$rc"
}
trap archive EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# 仅解析原生字段，整次运行使用同一个输入副本和同一套种子。
case_path="$run/cases/$file"
if ! "${ATK_PYTHON:-python}" - "$case_path" "$mem" > config/selection.txt 2>logs/input.log <<'PY'
import json, os, re, sys
from pathlib import Path

rows = json.loads(Path(sys.argv[1]).read_bytes())
if not isinstance(rows, list) or not rows or len({r["name"] for r in rows}) != 1:
    sys.exit("Expected one API and a nonempty case array")
name = rows[0]["name"]
if not name.startswith("torch.") or not all(part.isidentifier() and not part.startswith("__") for part in name.split(".")):
    sys.exit("Expected a dotted PyTorch API name")
ids = [r["id"] for r in rows]
if any(type(i) is not int or i < 0 for i in ids) or len(ids) != len(set(ids)):
    sys.exit("Invalid or duplicate case IDs")
for r in rows:
    if r["api"] != "pytorch" or r["api_type"] not in ("function", "method"):
        sys.exit(f"ID {r['id']}: expected native function or method")
    if (r.get("standard") or {}).get("acc") != "cv_fused_double_benchmark":
        sys.exit(f"ID {r['id']}: expected a double benchmark case")
seeds = {r.get("default_seed") is not None for r in rows}
if len(seeds) != 1:
    sys.exit("Mixed seed policies")
arg = sys.argv[2]
if arg == "auto":
    mids = [i for i in ids if 900000 <= i < 1000000]
else:
    mids = [] if arg == "none" else list(map(int, arg.split(",")))
memory = set(mids)
if len(memory) != len(mids) or not memory <= set(ids) or len(mids) == len(ids):
    sys.exit("Expected distinct existing memory IDs and at least one regular case. Check --memory-id or --no-memory.")
def requests_backward(value):
    if isinstance(value, list):
        return any(map(requests_backward, value))
    if isinstance(value, dict):
        return bool(value.get("backward")) or any(requests_backward(value.get(k)) for k in ("inputs", "method_inputs"))
    return False

if any(requests_backward(r) for r in rows if r["id"] in memory):
    sys.exit("Memory cases must be forward-only, including tensor inputs")
# 只验证并执行本次传入的确定性 ID，不按 JSON 顺序重新选例。
value = os.environ.get("DC_IDS", "")
if not re.fullmatch(r"[0-9]+(,[0-9]+)*", value):
    sys.exit("DC_IDS must contain comma-separated precision IDs")
dc = list(map(int, value.split(",")))
if len(dc) != len(set(dc)) or not set(dc) <= set(ids) - memory or any(900000 <= i < 1000000 for i in dc):
    sys.exit("DC_IDS must be distinct precision IDs from the supplied JSON")
print(f"DC IDs={dc}", file=sys.stderr)
Path("offline/accuracy_dc").mkdir()
Path("offline/accuracy_dc/ids.txt").write_text(",".join(map(str, dc)) + "\n")
print(",".join(map(str, mids)) or "none", "default_seed" if seeds.pop() else "id")
PY
then
  cat logs/input.log >&2
  printf 'input\tFAILED\n' >> status.tsv
  exit 2
fi
read -r mem policy < config/selection.txt
policy=${policy%$'\r'}
seed=()
if [[ $policy == default_seed ]]; then seed=(--disable_id_seed); fi
echo "GPU run: $run | memory IDs: $mem | seed: $policy"
failed=0

run_task() {
  local task=$1 node=$2 rc=0
  shift 2
  "${ATK_PYTHON:-python}" "$assets/../scripts/parallel_atk.py" gpu "$case_path" "$task" "$run/config/$node" \
    "${seed[@]}" "$@" 2>&1 | tee "logs/$task.log" || rc=$?
  # 逐个收集三项任务的原生报告。元数据保留 ATK 的层次结构。
  if "${ATK_PYTHON:-python}" - "$task" "$file" "$mem" "$rc" >>"logs/$task.log" 2>&1 <<'PY'
import json, math, re, shutil, sys
from pathlib import Path

task, file, mem, rc = sys.argv[1:]
root = Path("raw", task, "atk_output")
dest = Path("offline", task)
dest.mkdir(exist_ok=True)
reports = []
for folder in root.glob("*/report"):
    shutil.copytree(folder, dest / "report", dirs_exist_ok=True)
    reports.extend(folder.glob("*_reports_*.json"))
if task == "accuracy":
    for folder in root.glob("*/output"):
        shutil.move(str(folder), "offline/output")
if rc != "0" or len(reports) != 1:
    sys.exit(f"ATK exit {rc}, found {len(reports)} statistic reports")
rows = json.loads(Path("cases", file).read_bytes())
memory_ids = set() if mem == "none" else set(map(int, mem.split(",")))
if task == "accuracy_dc":
    selected = set(map(int, (dest / "ids.txt").read_text().split(",")))
    expected = {r["id"]: r for r in rows if r["id"] in selected}
else:
    expected = {r["id"]: r for r in rows if (r["id"] in memory_ids) == (task == "memory_device")}
stats = json.loads(reports[0].read_bytes())
def case_id(row):
    return int(next(row[k] for k in ("case_id", "编号", "id") if k in row))
if not expected or len(stats) != len(expected) or {case_id(r) for r in stats} != set(expected):
    sys.exit(f"Incomplete or unexpected IDs for {task}")
def count(meta):
    if isinstance(meta, list) and meta:
        return sum(count(part) for part in meta)
    if isinstance(meta, dict) and {"dtype", "shape", "stride"} <= meta.keys():
        return 1
    raise ValueError("Missing or malformed tensor metadata")
for result in stats:
    i = case_id(result)
    if result.get("运行结果", result.get("run_status")) != "SUCCESS":
        sys.exit(f"ID {i}: execution did not succeed")
    if task == "accuracy":
        folder = Path("offline/output/gpu_0", Path(file).stem, str(i))
        n = count(json.loads((folder / "output_info.json").read_bytes()))
        prefix = "output_grad_" if expected[i].get("backward") else "output_"
        files = {"output_info.json"} | {f"{prefix}{j}.pt" for j in range(n)}
        if {p.name for p in folder.iterdir()} != files or any(
                p.is_symlink() or not p.is_file() or p.stat().st_size == 0 for p in folder.iterdir()):
            sys.exit(f"ID {i}: inconsistent output files")
    elif task == "accuracy_dc":
        flags = [str(v).strip().lower() for k,v in result.items()
                 if "确定性计算结果" in k or "accuracy_dc_pass" in k]
        if not flags or not all(re.fullmatch(r"(?:-\s*)*(?:true|pass|1)(?:\s*-)*", flag) for flag in flags):
            sys.exit(f"ID {i}: determinism not confirmed: {flags}")
    else:
        for cn, en in (("总内存","mem_info"), ("分配内存","memory_allocated"), ("预留内存","memory_reserved")):
            values = [v for k,v in result.items() if cn in k or en in k]
            if not values or not any(0 <= float(v) < math.inf for v in values if v not in ("-", "", None)):
                sys.exit(f"ID {i}: missing {en}")
print(f"Verified {len(stats)} records")
PY
  then
    printf '%s\tOK\n' "$task" >> status.tsv
  else
    printf '%s\tFAILED\n' "$task" >> status.tsv
    echo "Check $run/logs/$task.log" >&2
    failed=1
  fi
}

run_task accuracy gpu_save.yaml --bm_device gpu --save_data output
run_task accuracy_dc gpu_dc.yaml --dc_loop_nums 10
if [[ $mem != none ]]; then
  run_task memory_device gpu_memory.yaml
else
  printf 'memory_device\tSKIPPED\n' >> status.tsv
fi
cat status.tsv
exit "$failed"
