"""Local ATK handoff. Generation and independent review are orchestrated by SKILL.md."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
import uuid

ROOT = Path(__file__).resolve().parent
GEN = ROOT / 'gen-atk-precision-cases'
REVIEW = ROOT / 'api-adaptation/subskill/review-torch-npu-api-ut/SKILL.md'
INPUT = ROOT / 'inputs'
RUNS = ROOT / 'runs'
TASKS = ('accuracy', 'accuracy_dc', 'memory_device')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def inputs():
    info = read(INPUT / 'apis.json')
    version = info['torch_version']
    require(re.fullmatch(r'\d+\.\d+\.\d+(?:[a-zA-Z0-9.+-]*)', version), '请填写完整 torch_version')
    source = info.get('pytorch_source')
    if source:
        source = (INPUT / source).resolve()
        require(source.is_dir(), f'源码目录不存在 {source}')
    apis = {}
    for row in info['apis']:
        name = row['name']
        require(re.fullmatch(r'torch(?:\.[A-Za-z_]\w*)+', name) and name not in apis, f'API 名无效或重复 {name}')
        files = [(INPUT / p).resolve() for p in row.get('materials', [])]
        require(all(p.exists() for p in files), f'{name} 有材料路径不存在')
        require(source or files or row.get('description') or row.get('signature'), f'{name} 缺少 API 资料')
        apis[name] = dict(api=name, torch_version=version, category='计算类',
                          signature=row.get('signature'), description=row.get('description'),
                          pytorch_source=str(source) if source else None, materials=list(map(str, files)))
    require(apis, 'API 清单为空')
    return version, apis


def case_info(path, apis):
    data = path.read_bytes()
    rows = json.loads(data)
    require(isinstance(rows, list) and rows, '需要非空 ATK JSON 数组')
    name = rows[0]['name']
    require(name in apis and all(x['name'] == name for x in rows), '每版 JSON 只允许一个清单内的 API')
    require(path.name == name.replace('.', '_') + '.json', '文件名应为 API 全名中的点改为下划线，后缀 .json')
    ids = set()
    for row in rows:
        i = row['id']
        require(type(i) is int and i >= 0 and i not in ids, f'ID 无效或重复 {i}')
        require(row['api'] == 'pytorch' and row['api_type'] in ('function', 'method')
                and row['standard']['acc'] == 'cv_fused_double_benchmark', f'非原生双标杆记录 {i}')
        ids.add(i)
    require(len({r.get('default_seed') is None for r in rows}) == 1, '种子策略不一致')
    memory = {i for i in ids if 900000 <= i < 1000000}
    require(ids - memory, '缺少精度用例')
    return name, data, hashlib.sha256(data).hexdigest(), ids - memory, memory


def endpoint():
    cfg = read(INPUT / 'gpu.json')
    require(set(cfg) <= {'mode', 'host', 'devices', 'python', 'workdir'}, 'GPU 配置仅接受示例字段，勿填密码或密钥')
    require(cfg['mode'] in ('local', 'ssh'), 'mode 应为 local 或 ssh')
    if cfg['mode'] == 'ssh':
        require(re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_.@-]*', cfg['host']), 'host 请使用 OpenSSH 主机别名')
    require(cfg['workdir'].startswith('/') and '\n' not in cfg['workdir'], 'GPU 工作目录须为 Linux 绝对路径')
    require(cfg['python'] and '\n' not in cfg['python'], 'python 请填写解释器路径')
    cards = cfg.get('devices')
    if 'devices' not in cfg:
        return cfg
    require(isinstance(cards, list) and cards and all(type(i) is int and i >= 0 for i in cards)
            and len(set(cards)) == len(cards),
            'devices 需要填写互不重复的 GPU 编号')
    return cfg


def invoke(cfg, script, **kw):
    argv = ['bash', '-c', 'set -euo pipefail\numask 077\n' + script]
    if cfg['mode'] == 'ssh':
        argv = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
                '-o', 'ConnectTimeout=15', cfg['host'], shlex.join(argv)]
    return subprocess.run(argv, **kw)


def available(cfg, requested=None):
    allowed = cfg.get('devices', [])
    cards = requested or allowed
    require(not allowed or set(cards) <= set(allowed), 'GPU 编号不在 devices 中')
    require(len(set(cards)) == len(cards) and all(i >= 0 for i in cards), 'GPU 卡号无效或重复')
    cmd = shlex.join([cfg['python'], '-', 'detect', *map(str, cards)])
    probe_script = (GEN / 'scripts/parallel_atk.py').read_bytes()
    idle = json.loads(invoke(cfg, cmd, input=probe_script, stdout=subprocess.PIPE, check=True).stdout)
    print('Idle GPU:', idle, flush=True)
    return idle


def env(cfg, card):
    return f"export CUDA_VISIBLE_DEVICES={card} ATK_PYTHON={shlex.quote(cfg['python'])}\n"


def probe(cfg, card, version):
    code = """import sys,torch,atk
from importlib.metadata import version
print('PyTorch',torch.__version__,'CUDA',torch.version.cuda,'ATK',version('atk'),'pydantic',version('pydantic'))
if (version('atk'), version('pydantic')) != ('26.12.25', '2.9.0'):
    raise SystemExit('Expected ATK 26.12.25 and pydantic 2.9.0')
from atk.tasks.task_plugins_register import AccuracyFactory, init_task_registry
if torch.__version__.split('+')[0] != sys.argv[1].split('+')[0]: raise SystemExit('PyTorch version mismatch')
if not torch.cuda.is_available(): raise SystemExit('CUDA unavailable')
print(torch.cuda.get_device_name(0),torch.cuda.mem_get_info(0))
init_task_registry()
for name in ('cv_fused_double_benchmark', 'single_bm'):
    if not AccuracyFactory.get_accuracy(name).__module__.startswith('atk.'):
        raise SystemExit(f'ATK built-in comparator unavailable: {name}')
"""
    invoke(cfg, env(cfg, card) + 'command -v tar sha256sum >/dev/null\n'
           + '"$ATK_PYTHON" -c ' + shlex.quote(code) + ' ' + shlex.quote(version), check=True)


def payload(path, data):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as tar:
        files = {path.name: data}
        for f in ['scripts/run_gpu_atk.sh', 'scripts/parallel_atk.py'] + [f'assets/gpu_{s}.yaml' for s in ('save', 'dc', 'memory')]:
            files[f] = (GEN / f).read_bytes().replace(b'\r\n', b'\n')
        for name, content in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            info.mode = 0o600
            tar.addfile(info, io.BytesIO(content))
    return buf.getvalue()


def verify(archive, job):
    wanted = {'cases/' + job['file'], 'status.tsv', 'offline/accuracy_dc/ids.txt'}
    found = {}
    # Read selected entries without extracting paths or loading tensor files into memory.
    with tarfile.open(archive, 'r|gz') as tar:
        for item in tar:
            if item.name in wanted:
                require(item.isfile() and item.name not in found, '结果包包含无效或重复记录')
                found[item.name] = tar.extractfile(item).read()
    require(hashlib.sha256(found['cases/' + job['file']]).hexdigest() == job['sha256'], '归档中的 JSON 与检视版不一致')
    status = dict(line.split('\t') for line in found['status.tsv'].decode().splitlines()[1:])
    print(json.dumps(status, ensure_ascii=False))
    if archive.name.endswith('-incomplete.tar.gz'):
        return False
    dc = list(map(int, found['offline/accuracy_dc/ids.txt'].decode().strip().split(',')))
    require(dc == job['dc_ids'], '确定性 ID 与送测清单不符')
    expected = dict.fromkeys(TASKS, 'OK')
    if not job['memory_count']:
        expected['memory_device'] = 'SKIPPED'
    require(status == expected, '任务状态缺失或与选例不一致')
    return True


def fetch(cfg, out):
    job = read(out / 'job.json')
    require(job['endpoint'] == [cfg['mode'], cfg.get('host'), cfg['workdir']], '请恢复本次运行的原 GPU 配置')
    require(re.fullmatch(r'atk-[0-9a-f]{32}', job['id']), '运行 ID 不合法')
    cd = 'cd ' + shlex.quote(cfg['workdir'].rstrip('/') + '/' + job['id']) + '\n'
    index = invoke(cfg, cd + 'sha256sum -- *-complete.tar.gz 2>/dev/null || sha256sum -- *-incomplete.tar.gz',
                   stdout=subprocess.PIPE, check=True).stdout.decode().strip()
    match = re.fullmatch(r'([0-9a-f]{64}) [ *]([A-Za-z0-9_.-]+-(?:in)?complete\.tar\.gz)', index)
    require(match, '结果包缺失或有多个，请核对任务目录')
    sha, name = match.groups()
    archive = out / name
    if not archive.exists() or digest(archive) != sha:
        temp = out / (name + '.part')
        with temp.open('wb') as f:
            invoke(cfg, cd + 'cat -- ' + name, stdout=f, check=True)
        require(digest(temp) == sha, '结果包 SHA256 不符，重新 fetch')
        temp.replace(archive)
    print(archive, sha)
    return verify(archive, job)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('check')
    sub.add_parser('list')
    sub.add_parser('fetch').add_argument('out', type=Path)
    sub.add_parser('review').add_argument('case', type=Path)
    run = sub.add_parser('run')
    run.add_argument('case', type=Path)
    run.add_argument('--device', type=int, action='append', help='可重复指定，默认使用允许范围内的全部空闲卡')
    args = parser.parse_args()
    if args.action == 'fetch':
        return 0 if fetch(endpoint(), args.out) else 1
    version, apis = inputs()
    if args.action == 'list':
        print(json.dumps(list(apis.values()), indent=2, ensure_ascii=False))
        return 0
    if args.action == 'check':
        cfg = endpoint()
        for card in available(cfg):
            probe(cfg, card, version)
        return 0
    name, data, sha, regular, memory = case_info(args.case, apis)
    if args.action == 'review':
        print(f'读取 {REVIEW}，独立列出应测输入，再按计算类 ATK 规则只读检视本版 JSON。'
              '仅查以下材料及其引用。按 ID 和字段给出漏项、依据和最小补例。实测项标为待验证。')
        print(json.dumps(dict(apis[name], device='GPU', case=str(args.case.resolve()), sha256=sha),
                         ensure_ascii=False, indent=2))
        return 0
    approval = read(args.case.parent / 'review.json')
    require(approval['decision'] == 'approved' and approval['sha256'] == sha and approval['api'] == name,
            '本版 JSON 未通过独立检视或已变更')
    require(approval['reviewer_id'] and approval['generator_id'] and approval['reviewer_id'] != approval['generator_id'],
            '生成与检视须使用独立会话')
    dc = approval['dc_ids']
    require(isinstance(dc, list) and dc and all(type(i) is int for i in dc)
            and len(dc) == len(set(dc)) and set(dc) <= regular, 'dc_ids 必须是去重后的精度 ID')
    cfg = endpoint()
    cards = available(cfg, args.device)
    for card in cards:
        probe(cfg, card, version)
    job = dict(id='atk-' + uuid.uuid4().hex, api=name, file=args.case.name, sha256=sha,
               torch_version=version, devices=cards, device=cards[0] if len(cards) == 1 else None,
               endpoint=[cfg['mode'], cfg.get('host'), cfg['workdir']],
               dc_ids=dc, precision_count=len(regular), memory_count=len(memory))
    out = RUNS / name / 'gpu' / job['id']
    out.mkdir(parents=True, exist_ok=False)
    (out / 'job.json').write_text(json.dumps(job, indent=2), encoding='utf-8')
    print('Result directory:', out, flush=True)
    command = env(cfg, ','.join(map(str, cards))) + 'mkdir -p -- ' + shlex.quote(cfg['workdir']) + '\ncd ' + shlex.quote(cfg['workdir'])
    command += '\nmkdir ' + job['id'] + '\ncd ' + job['id'] + '\ntar -xzf -\n'
    command += 'export DC_IDS=' + ','.join(map(str, dc)) + '\nbash scripts/run_gpu_atk.sh --case ' + shlex.quote(args.case.name)
    proc = invoke(cfg, command, input=payload(args.case, data))
    ok = fetch(cfg, out)
    return 0 if ok and proc.returncode == 0 else 1


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, KeyError, TypeError, ValueError, IndexError, subprocess.SubprocessError, tarfile.TarError) as exc:
        print(f'ATK: {exc}', file=sys.stderr)
        sys.exit(2)
