"""Bounded private diagnostics for an exact-owned native process, never an ACK."""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import contextlib
from .native_admission import host_resources


def identity(pid):
    try:
        value=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()
        return dict(pid=int(pid),start_ticks=value[19],group=int(value[2]),state=value[0])
    except (OSError,IndexError):
        return None


def capture(client, event, details):
    root=Path(client.log.name).parent
    directory=root/'native-diagnostics';directory.mkdir(mode=0o700,exist_ok=True)
    token=str(time.time_ns());record=dict(event=event,at=time.time(),details=details,
        resources=host_resources(),native_progress=dict(getattr(client.bridge,'_native_progress',{})or{}),
        model_visible=False,commands_replayed=False)
    actual=None;pid=None;verified=False
    try:
        # The bootstrap ready receipt exists even before SDK thread setup. A
        # process may already be gone by the time an explicit SDK error is read;
        # preserve that fact instead of silently losing the whole diagnostic.
        config=root/'native-thread-config.json'
        if not config.exists():config=root/'native-trace-ready.json'
        row=json.loads(config.read_text());pid=int(row['pid']);actual=identity(pid)
        record['native_receipt']=config.name
        verified=bool(actual is not None and actual['start_ticks']==str(row['start_ticks'])
            and actual['group']==client.proc.pid and row.get('process_group')==client.proc.pid)
        record['ownership_status']='verified'if verified else 'unavailable_or_generation_mismatch'
        record['receipt_identity']={k:row.get(k)for k in ('pid','start_ticks','process_group')}
    except (OSError,ValueError,KeyError,TypeError)as exc:
        record['ownership_status']='receipt_unavailable'
        record['ownership_error']=type(exc).__name__
    record['identity']=actual
    path=directory/(token+'.json')
    def still_owned():
        current=identity(pid)
        return current is not None and all(current[k]==actual[k] for k in ('pid','start_ticks','group'))
    def save():
        temporary=path.with_suffix('.tmp')
        with os.fdopen(os.open(temporary,os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600),'w')as stream:
            json.dump(record,stream,indent=2)
        temporary.replace(path)
    if not verified:
        record['stack_unavailable_reason']='Native process identity could not be verified; no signal or debugger attach was attempted.'
        record['finished_at']=time.time()
        with contextlib.suppress(OSError):save()
        return
    try:
        status=Path('/proc',str(pid),'status').read_text().splitlines()
        record['native_process']={line.split(':',1)[0]:line.split(':',1)[1].strip()
            for line in status if line.split(':',1)[0]in
            {'State','Threads','VmPeak','VmSize','VmRSS','VmHWM','FDSize'}}
        ready=root/'native-trace-ready.json'
        if ready.exists():
            value=json.loads(ready.read_text())
            if (str(value.get('start_ticks'))==actual['start_ticks']
                    and value.get('pid')==pid and still_owned()):
                os.kill(pid,signal.SIGUSR2)
                record['python_signal_dump_requested']=True
        save()
        # C worker threads carry USD/network/GPU waits absent from Python stacks.
        debugger=shutil.which('gdb')
        if debugger and still_owned():
            output=directory/(token+'.native-stack.txt')
            with os.fdopen(os.open(output,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'w')as stream:
                try:
                    result=subprocess.run([debugger,'-q','-nx','--batch','-p',str(pid),
                        '-ex','set pagination off','-ex','thread 1','-ex','bt 24',
                        '-ex','thread apply all bt 12','-ex','detach'],
                        stdout=stream,stderr=subprocess.STDOUT,timeout=8)
                    record['native_stack_returncode']=result.returncode
                except subprocess.TimeoutExpired:
                    record['native_stack_timeout']=True
            record['native_stack_file']=output.name
    except Exception as exc:
        record['diagnostic_error']=type(exc).__name__
    finally:
        record['finished_at']=time.time()
        with contextlib.suppress(OSError):
            save()
