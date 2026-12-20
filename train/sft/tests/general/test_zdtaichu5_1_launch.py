# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import os
import pytest
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path


@pytest.fixture
def launch(tmp_path):
    source = Path(__file__).resolve().parents[2] / 'examples/models/zdtaichu5_1'
    scripts = tmp_path / 'repo with spaces/examples/models/zdtaichu5_1'
    scripts.mkdir(parents=True)
    for name in ('train_config.sh', 'run_train.sh', 'train_control.sh'):
        shutil.copy2(source / name, scripts / name)
    model = tmp_path / 'model with spaces'
    model.mkdir()
    (model / 'config.json').write_text(
        json.dumps({
            'model_type': 'zdtaichu5_1',
            'llm_config': {
                'max_position_embeddings': 262144,
                'linear_num_key_heads': 16,
                'linear_num_value_heads': 32
            }
        }))
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(
        json.dumps({
            'format': 'swift-standard',
            'datasets': [str(tmp_path)],
            'weights': [1.],
            'stats': {
                'train': 8
            }
        }))
    bins = tmp_path / 'bin'
    bins.mkdir()
    (bins / 'python').symlink_to(sys.executable)
    # Keep launcher tests independent of the machine's Megatron installation.
    packages = tmp_path / 'packages'
    packages.mkdir()
    (packages / 'mcore_bridge.py').write_text('')
    dist = packages / 'mcore_bridge-1.6.5.dist-info'
    dist.mkdir()
    (dist / 'METADATA').write_text('Metadata-Version: 2.1\nName: mcore-bridge\nVersion: 1.6.5\n')
    env = dict(os.environ)
    env.update(
        PATH=str(bins) + os.pathsep + env['PATH'],
        PYTHONPATH=str(packages) + os.pathsep + env.get('PYTHONPATH', ''),
        NODES='node-a node-b',
        SSH_USER='trainer',
        CONDA_ENV='',
        VENV_PATH='',
        MODEL=str(model),
        DATA_MANIFEST=str(manifest),
        OUTPUT_DIR=str(tmp_path / 'output with spaces'),
        MASTER_ADDR='',
        NPROC_PER_NODE='2',
        TP='1',
        PP='1',
        CP='1',
        NUM_TRAIN_EPOCHS='1',
        GLOBAL_BATCH_SIZE='4',
        STOP_TIMEOUT='1',
        FAKE_SSH_LOG=str(tmp_path / 'ssh.jsonl'),
        FAKE_TRAIN_LOG=str(tmp_path / 'train.json'),
    )
    for name in ('CONFIG_FILE', 'NNODES', 'NODE_RANK'):
        env.pop(name, None)

    def executable(name, body):
        path = bins / name
        path.write_text('#!' + sys.executable + '\n' + body)
        path.chmod(0o755)

    executable('id', "import os, sys\nif sys.argv[1:] == ['-u']: print(0)\nelse: os.execv('/usr/bin/id', sys.argv)\n")
    executable('chown', 'pass\n')
    executable(
        'ssh', '''import json, os, shlex, subprocess, sys
remote = sys.argv[-1]
parts = shlex.split(remote)
inner = parts[parts.index('-c') + 1]
event = {'host': sys.argv[-2], 'inner': inner, 'launch': inner.startswith('nohup ')}
with open(os.environ['FAKE_SSH_LOG'], 'a') as f:
    f.write(json.dumps(event) + '\\n')
if os.environ.get('FAKE_SSH_FAIL') == sys.argv[-2]:
    sys.exit(23)
if event['launch'] and os.environ.get('FAKE_SSH_FAIL_LAUNCH') == sys.argv[-2]:
    sys.exit(24)
if event['launch']:
    print('launched')  # Do not launch training during controller tests.
else:
    env = dict(os.environ)
    for key in ('MODEL', 'DATA_MANIFEST', 'GLOBAL_BATCH_SIZE', 'NPROC_PER_NODE', 'NUM_TRAIN_EPOCHS'):
        env.pop(key, None)  # Simulate a fresh SSH login; use the frozen configuration.
    sys.exit(subprocess.run(['bash', '-c', inner], env=env).returncode)
''')
    executable(
        'megatron', '''import json, os, signal, subprocess, sys, time
child = subprocess.Popen(['sleep', '60'])
def stop(*args):
    child.wait(timeout=5)
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
with open(os.environ['FAKE_TRAIN_LOG'], 'w') as f:
    json.dump({'args': sys.argv[1:], 'nnodes': os.environ['NNODES'],
               'rank': os.environ['NODE_RANK'], 'master': os.environ['MASTER_ADDR'],
               'activated': os.environ.get('FAKE_ACTIVATED'),
               'child': child.pid}, f)
time.sleep(60)
''')
    return scripts, env


def control(launch, *args, **overrides):
    scripts, env = launch
    return subprocess.run(['bash', str(scripts / 'train_control.sh'), *args],
                          env={
                              **env,
                              **overrides
                          },
                          text=True,
                          capture_output=True,
                          timeout=20)


def test_multinode_dry_run_and_single_node_compatibility(launch):
    scripts, env = launch
    result = control(launch, 'start', '--dry-run')
    assert result.returncode == 0, result.stderr
    assert 'NNODES=2 NODE_RANK=0 NPROC_PER_NODE=2 MASTER_ADDR=node-a' in result.stdout
    assert 'DP=4 accumulation=1' in result.stdout
    assert '[Launch] rank=0 host=node-a' in result.stdout
    assert '[Launch] rank=1 host=node-b' in result.stdout
    assert not Path(env['OUTPUT_DIR']).exists()
    assert not Path(env['FAKE_SSH_LOG']).exists()
    assert '--num_train_epochs 1' in result.stdout
    assert '--streaming true' in result.stdout
    assert '--train_iters 301' in result.stdout
    local = subprocess.run(['bash', str(scripts / 'run_train.sh'), '--dry-run'],
                           env=env,
                           text=True,
                           capture_output=True,
                           timeout=10)
    assert local.returncode == 0, local.stderr
    assert 'NNODES=1 NODE_RANK=0 NPROC_PER_NODE=2 MASTER_ADDR=127.0.0.1' in local.stdout


@pytest.mark.parametrize('environment', ['venv', 'conda'])
@pytest.mark.parametrize('dry_run', [False, True])
def test_controller_activates_python_before_local_preflight(launch, environment, dry_run):
    scripts, env = launch
    bins = scripts.parents[3] / 'bin'
    (bins / 'python').unlink()
    # Model a root login with shell/coreutils but no Python on PATH.
    bare = bins / 'shell-tools'
    bare.mkdir()
    for command in ('bash', 'dirname', 'date', 'mkdir', 'cp', 'env'):
        (bare / command).symlink_to(shutil.which(command))
    env['PATH'] = str(bins) + os.pathsep + str(bare)
    python_env = scripts.parent / 'python environment'
    (python_env / 'bin').mkdir(parents=True)
    (python_env / 'bin/python').symlink_to(sys.executable)
    activate = f'export PATH={shlex.quote(str(python_env / "bin"))}:"$PATH"\n'
    if environment == 'venv':
        (python_env / 'bin/activate').write_text(activate)
        env['VENV_PATH'] = str(python_env)
    else:
        conda_sh = python_env / 'conda.sh'
        conda_sh.write_text('conda() {\n' + activate + '}\n')
        env.update(CONDA_ENV='configured-env', CONDA_SH=str(conda_sh))
    assert shutil.which('python', path=env['PATH']) is None
    result = control(launch, 'start', *(['--dry-run'] if dry_run else []))
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'DP=4 accumulation=1' in result.stdout
    if dry_run:
        assert not Path(env['FAKE_SSH_LOG']).exists()
        assert not Path(env['OUTPUT_DIR']).exists()


@pytest.mark.parametrize('overrides', [{
    'NODES': 'node-a node-a'
}, {
    'TP': '0'
}, {
    'GLOBAL_BATCH_SIZE': '3'
}, {
    'MASTER_PORT': '65536'
}, {
    'NUM_TRAIN_EPOCHS': '0'
}, {
    'NUM_TRAIN_EPOCHS': '1.5'
}])
def test_invalid_configuration_never_dispatches(launch, overrides):
    result = control(launch, 'start', '--dry-run', **overrides)
    assert result.returncode != 0
    assert not Path(launch[1]['FAKE_SSH_LOG']).exists()


def test_outdated_mcore_bridge_never_dispatches(launch):
    scripts, env = launch
    metadata = scripts.parents[3] / 'packages/mcore_bridge-1.6.5.dist-info/METADATA'
    metadata.write_text('Metadata-Version: 2.1\nName: mcore-bridge\nVersion: 1.6.4\n')
    result = control(launch, 'start')
    assert result.returncode != 0
    assert 'requires mcore-bridge>=1.6.5 (installed: 1.6.4)' in result.stderr
    assert '-m pip install' in result.stderr
    assert not Path(env['FAKE_SSH_LOG']).exists()
    assert not Path(env['OUTPUT_DIR']).exists()


def test_start_freezes_overrides_and_preflights_all_nodes(launch):
    manifest_path = Path(launch[1]['DATA_MANIFEST'])
    manifest = json.loads(manifest_path.read_text())
    manifest['stats']['train'] = 32041
    manifest_path.write_text(json.dumps(manifest))
    result = control(launch, 'start', NUM_TRAIN_EPOCHS='3')
    assert result.returncode == 0, result.stdout + result.stderr
    env = launch[1]
    events = [json.loads(line) for line in Path(env['FAKE_SSH_LOG']).read_text().splitlines()]
    assert len(events) == 4
    assert not any(event['launch'] for event in events[:2])
    assert all(event['launch'] for event in events[2:])
    backup = Path(env['OUTPUT_DIR']) / 'config_backups'
    assert len(list(backup.glob('*_train_config.sh'))) == 1
    resolved, = backup.glob('*_resolved.sh')
    assert 'export GLOBAL_BATCH_SIZE=4' in resolved.read_text()
    assert 'export NPROC_PER_NODE=2' in resolved.read_text()
    assert 'export NUM_TRAIN_EPOCHS=3' in resolved.read_text()
    assert result.stdout.count('--num_train_epochs 3') == 3  # Local preflight and both fresh SSH logins.
    assert result.stdout.count('--train_iters 24035') == 3  # Same automatically derived cap on all nodes.


def test_streaming_epoch_cap_falls_back_to_jsonl_lines_without_loading_media(launch):
    scripts, env = launch
    source = scripts.parent / 'episodes.jsonl'
    # Preflight needs only row counts, and must not attempt to decode media.
    source.write_text('{"images":["missing.png"]}\n\n{"images":["also-missing.png"]}\n')
    Path(env['DATA_MANIFEST']).write_text(
        json.dumps({
            'format': 'swift-standard',
            'datasets': [str(source)],
            'weights': [1.]
        }))
    result = control(launch, 'start', '--dry-run')
    assert result.returncode == 0, result.stderr
    assert 'source_rows=2' in result.stderr
    assert '--streaming true' in result.stdout
    assert '--num_train_epochs 1' in result.stdout
    assert '--train_iters 301' in result.stdout


def test_cli_epoch_override_updates_auto_step_cap(launch):
    scripts, env = launch
    manifest_path = Path(env['DATA_MANIFEST'])
    manifest = json.loads(manifest_path.read_text())
    manifest['stats']['train'] = 32041
    manifest_path.write_text(json.dumps(manifest))
    result = subprocess.run(['bash', str(scripts / 'run_train.sh'), '--dry-run', '--num_train_epochs', '2'],
                            env=env,
                            text=True,
                            capture_output=True,
                            timeout=10)
    assert result.returncode == 0, result.stderr
    assert '--num_train_epochs 2' in result.stdout
    assert '--train_iters 16024' in result.stdout


def test_failed_preflight_never_launches_any_node(launch):
    result = control(launch, 'start', FAKE_SSH_FAIL='root@node-b')
    assert result.returncode != 0
    events = [json.loads(line) for line in Path(launch[1]['FAKE_SSH_LOG']).read_text().splitlines()]
    assert len(events) == 2
    assert not any(event['launch'] for event in events)


def test_failed_dispatch_rolls_back_only_the_new_job(launch):
    result = control(launch, 'start', FAKE_SSH_FAIL_LAUNCH='root@node-b')
    assert result.returncode != 0
    events = [json.loads(line) for line in Path(launch[1]['FAKE_SSH_LOG']).read_text().splitlines()]
    assert len(events) == 6
    assert all('__stop' in event['inner'] and 'ssh' in event['inner'] for event in events[-2:])


def test_public_status_and_stop_when_idle(launch):
    status = control(launch, 'status')
    assert status.returncode == 1
    assert status.stdout.count('Not running.') == 2
    assert control(launch, 'stop').returncode == 0


def test_worker_rendezvous_status_and_group_stop(launch):
    scripts, env = launch
    venv = scripts.parent / 'venv with spaces'
    (venv / 'bin').mkdir(parents=True)
    (venv / 'bin/activate').write_text(f'export VIRTUAL_ENV={shlex.quote(str(venv))}\nexport FAKE_ACTIVATED=yes\n')
    env.update(VENV_PATH=str(venv), CONDA_ENV='venv-must-take-priority')
    job = 'test-job'
    with open(Path(env['OUTPUT_DIR']).parent / 'worker.log', 'w') as log:
        worker = subprocess.Popen([
            'setsid', 'bash',
            str(scripts / 'train_control.sh'), '__worker', '1', '2', 'node-a', job,
            str(Path(env['OUTPUT_DIR']) / 'run_logs')
        ],
                                  env={
                                      **env, 'ZDTAICHU_SWIFT_WORKER': job + ':1'
                                  },
                                  stdout=log,
                                  stderr=log)
        try:
            for _ in range(100):
                if Path(env['FAKE_TRAIN_LOG']).is_file() or worker.poll() is not None:
                    break
                time.sleep(.05)
            assert worker.poll() is None
            recorded = json.loads(Path(env['FAKE_TRAIN_LOG']).read_text())
            assert (recorded['nnodes'], recorded['rank'], recorded['master']) == ('2', '1', 'node-a')
            assert recorded['activated'] == 'yes'
            assert control(launch, '__status', '1').returncode == 0
            assert control(launch, '__stop', '1').returncode == 0
            worker.wait(timeout=5)
            assert control(launch, '__status', '1').returncode == 1
            assert not Path('/proc/' + str(recorded['child'])).exists()
        finally:
            if worker.poll() is None:
                os.killpg(worker.pid, signal.SIGKILL)
                worker.wait(timeout=5)


def test_stale_pid_cannot_stop_an_unrelated_process(launch):
    process = subprocess.Popen(['setsid', 'sleep', '60'])
    try:
        state = Path(launch[1]['OUTPUT_DIR']) / '.train_control'
        state.mkdir(parents=True)
        # Even a correct PID/start time needs this controller's environment marker.
        fields = Path(f'/proc/{process.pid}/stat').read_text().rsplit(') ', 1)[1].split()
        (state / 'rank0.pid').write_text(f'{process.pid} {fields[19]} stale-job:0\n')
        assert control(launch, '__stop', '0').returncode == 0
        assert process.poll() is None
    finally:
        process.terminate()
        process.wait(timeout=5)
