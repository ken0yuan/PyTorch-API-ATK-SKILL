"""Run from a GPU work directory or an unpacked GPU archive on the NPU host."""
import importlib
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType

ROOT = Path.cwd()


def idle(backend, allowed=()):
    def query(*args):
        return subprocess.check_output(args, text=True)

    if backend == 'gpu':
        visible = os.getenv('CUDA_VISIBLE_DEVICES')
        inventory = query('nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader')
        busy = query('nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader').split()
        cards = []
        for line in inventory.splitlines():
            index, uuid = map(str.strip, line.split(','))
            if visible is not None and not {index, uuid}.intersection(visible.split(',')):
                continue
            if uuid not in busy:
                cards.append(int(index))
    else:
        visible = os.getenv('ASCEND_RT_VISIBLE_DEVICES')
        cards = [int(i) for i in re.findall(r'No running processes found in NPU\s+(\d+)', query('npu-smi', 'info'))]
        if visible is not None:
            cards = [i for i in cards if str(i) in visible.split(',')]
    usable = sorted(set(cards)) if not allowed else [i for i in allowed if i in cards]
    if len(set(allowed)) != len(allowed) or any(i < 0 for i in allowed):
        raise SystemExit(f'Invalid {backend} device IDs')
    if not usable:
        raise SystemExit(f'No idle {backend} device in the allowed set')
    return usable


def worker():
    # 子模块预加载和 ATK 必须在同一个解释器中完成。
    import torch
    sys.argv.pop(1)
    case = Path(sys.argv[sys.argv.index('-c') + 1])
    parts = json.loads(case.read_bytes())[0]['name'].split('.')
    parent = torch
    for i, part in enumerate(parts[1:-1], start=1):
        try:
            parent = getattr(parent, part)
        except AttributeError:
            if not isinstance(parent, ModuleType) or '__path__' not in vars(parent) or part.startswith('__'):
                raise
            parent = importlib.import_module('.'.join(parts[:i + 1]))
    runpy.run_module('atk', run_name='__main__', alter_sys=True)


def selections(case):
    rows = json.loads(case.read_bytes())
    mem, policy = Path('config/selection.txt').read_text().split()
    memory = [] if mem == 'none' else list(map(int, mem.split(',')))
    dc = list(map(int, Path('offline/accuracy_dc/ids.txt').read_text().strip().split(',')))
    ids = [r['id'] for r in rows]
    regular = set(ids) - set(memory)
    if policy not in ('default_seed', 'id') or any((r.get('default_seed') is not None) != (policy == 'default_seed') for r in rows):
        raise ValueError('Seed policy mismatch')
    if (len(ids) != len(set(ids)) or not regular or not dc or not set(dc) <= regular
            or len(set(dc)) != len(dc) or len(set(memory)) != len(memory) or not set(memory) <= set(ids)):
        raise ValueError('Invalid case selection')
    return rows, policy, dict(accuracy=[i for i in ids if i in regular], accuracy_dc=dc, memory_device=memory)


def dispatch(backend, cards, case, task, ids, node, opts):
    gpu = backend == 'gpu'
    target = ROOT / ('logs' if gpu else 'reports') / task
    target.mkdir(parents=True)
    work = ROOT / 'raw' / task
    merged = work / 'atk_output/merged' if gpu else target
    variable = 'CUDA_VISIBLE_DEVICES' if gpu else 'ASCEND_RT_VISIBLE_DEVICES'
    chunks = {c: ids[j::len(cards)] for j, c in enumerate(cards[:len(ids)])}
    print(backend, task, 'cases per card:', {c: len(batch) for c, batch in chunks.items()}, flush=True)

    def launch(card):
        folder = target / str(card)
        folder.mkdir()
        (work / str(card)).mkdir(parents=True)
        selected = json.dumps(chunks[card])
        (folder / 'ids.json').write_text(selected)
        cmd = [sys.executable, '-u', str(Path(__file__).resolve()), 'worker', 'task', '-c', str(case),
               '-n', str(node), '-wl', selected, '--save_report_json', *opts]
        with (folder / 'run.log').open('w') as log:
            rc = subprocess.call(cmd, cwd=work / str(card), env={**os.environ, variable: str(card)},
                                 stdout=log, stderr=subprocess.STDOUT)
        (folder / 'exit_status').write_text(str(rc))
        return rc

    with ThreadPoolExecutor(len(chunks)) as pool:
        codes = list(pool.map(launch, chunks))
    results = {}
    ok = not any(codes)
    for card, batch in chunks.items():
        folder = target / str(card)
        raw = work / str(card) / 'atk_output'
        for source in raw.glob('*/report'):
            shutil.copytree(source, folder / 'report', dirs_exist_ok=True)
        reports = list(folder.glob('report/*_reports_*.json'))
        stats = json.loads(reports[0].read_bytes()) if len(reports) == 1 else []
        actual = [int(next(r[k] for k in ('编号', 'case_id', 'id') if k in r)) for r in stats]
        if len(actual) != len(batch) or set(actual) != set(batch):
            print(task, card, 'missing', sorted(set(batch) - set(actual)), 'reported', actual)
            ok = False
        results.update(zip(actual, stats))
        if gpu and task == 'accuracy':
            dest = merged / 'output/gpu_0' / case.stem
            dest.mkdir(parents=True, exist_ok=True)
            expected = set(map(str, batch))
            for src in raw.glob(f'*/output/gpu_0/{case.stem}/*'):
                if src.name not in expected or (dest / src.name).exists():
                    raise ValueError(f'Unexpected output {src}')
                src.rename(dest / src.name)
    report = merged / 'report'
    report.mkdir(exist_ok=True, parents=True)
    (report / f'{case.stem}_reports_{task}.json').write_text(
        json.dumps([results[i] for i in ids if i in results], ensure_ascii=False), encoding='utf-8')
    return ok


def npu(allowed):
    case, = (ROOT / 'cases').glob('*.json')
    rows, policy, tasks = selections(case)
    output = ROOT / 'offline/output'
    cards = idle('npu', allowed)
    # ATK 按本次正向的可求导输出数量读取梯度序列的前 N 项。
    regular = set(tasks['accuracy'])
    for r in rows:
        if r.get('backward') and r['id'] not in regular:
            raise ValueError(f"Memory ID {r['id']} must be forward-only")
        if r.get('backward'):
            rel = Path(case.stem) / str(r['id'])
            folder = ROOT / 'grad' / rel
            folder.mkdir(parents=True, exist_ok=True)
            source = output / 'gpu_0' / rel
            if not (source / 'output_grad_0.pt').is_file():
                raise ValueError(f'Missing upstream gradient: {rel}')
            for src in source.glob('output_grad_*.pt'):
                dst = folder / src.name.replace('output_grad_', 'grad_input_')
                if not dst.exists() or not dst.samefile(src):
                    os.link(src, dst)
    ok = True
    for task, ids in tasks.items():
        if not ids:
            continue
        opts = ['--disable_id_seed'] if policy == 'default_seed' else []
        node = ROOT / 'reports' / (task + '.yaml')
        node.parent.mkdir(exist_ok=True)
        config = f'nodes:\n  - backend: npu\n    devices: [0]\n    task: [{task}]\n'
        if task == 'accuracy':
            config += f'    grad_input_path: {json.dumps(str(ROOT / "grad"))}\n'
            config += '  - backend: gpu\n    devices: [0]\n    task: [accuracy_load]\n'
            config += f'    output_path: {json.dumps(str(output))}\n'
            opts += ['--bm_device', 'cpu', '--save_data', 'output']
        elif task == 'accuracy_dc':
            opts += ['--dc_loop_nums', '10']
        else:
            opts += ['--single_process']
        node.write_text(config)
        ok &= dispatch('npu', idle('npu', cards), case, task, ids, node, opts)
    return ok


if __name__ == '__main__':
    mode, *args = sys.argv[1:]
    if mode == 'worker':
        worker()
    elif mode == 'detect':
        print(json.dumps(idle('gpu', list(map(int, args)))))
    elif mode == 'gpu':
        case, task, node, *opts = args
        _, _, tasks = selections(Path(case))
        sys.exit(not dispatch('gpu', idle('gpu'), Path(case), task, tasks[task], node, ['--single_process', *opts]))
    elif mode == 'npu':
        sys.exit(not npu(list(map(int, args))))
    else:
        raise SystemExit('Expected gpu or npu')
