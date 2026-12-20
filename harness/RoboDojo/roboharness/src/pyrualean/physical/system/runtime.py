"""Independent actor/debugger contexts with a shared evidence workspace.

The public transcript is chronological; request histories are separated by role.
No hidden reasoning is reconstructed. Only provider-returned text/tool calls are logged.
"""
import json
import os
import time
from pathlib import Path

from ...openai_runtime import (_Transcript, _usage_fields, openai_tools, httpx_transport,
                               _parse_arguments)
from .prompts import ACTOR, DEBUGGER
from .budget import PhysicalBudget, resolve_budget_mode
from .context import WorkspaceUpdates, tool_result_text, actor_reply_sections
from ...hosts.xpolicylab_bridge import NativeClientUnavailable


def _assert_main_available(toolkit):
    env = toolkit.robo._backend.toolkit._primitives.env
    check = getattr(env, 'assert_available', None)
    if check is not None:
        check()


def _close_branch_resources(toolkit, clock, warnings):
    """Retire optional retained branches even if another cleanup stage fails."""
    try:
        toolkit.branches.close('episode ended')
    finally:
        try:
            with clock.infrastructure('prewarm_cleanup'):
                toolkit.branches.close_prewarm()
        finally:
            manager = getattr(toolkit, '_branch_reuse_manager', None)
            if manager is not None:
                try:
                    with clock.infrastructure('branch_reuse_cleanup'):
                        complete = manager.close(timeout_s=45)
                except Exception as exc:
                    warnings.append('branch reuse cleanup: '+str(exc))
                    toolkit.store.event('branch_reuse_cleanup', complete=False, error=str(exc))
                else:
                    toolkit.store.event('branch_reuse_cleanup', complete=complete is True)
                    if complete is not True:
                        warnings.append('branch reuse cleanup incomplete; retained native ownership requires cleanup')


def run_physical_agent(prompt_text, image_paths, arm_toolkit, *, model, base_url, api_key,
                       max_turns, budget_s, out_dir, transport=None, on_timeout=None,
                       should_stop=None, temperature=None, max_tokens=4096, extra_body=None,
                       request_timeout_s=180, retries=3, budget_mode=None,
                       wall_budget_s=None, max_model_requests=65, **unused):
    if isinstance(max_model_requests, bool) or not isinstance(max_model_requests, int) or max_model_requests < 1:
        raise ValueError('max_model_requests must be a positive integer')
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    toolkit = arm_toolkit
    toolkit.require_model_annotations = True
    histories = {role: _Transcript(root/'agents'/role) for role in ('actor','debugger')}
    posts = {'actor': transport or httpx_transport(api_key)}
    # Responses transports cache native reasoning by history index; sharing the cache
    # across two histories would replay another agent's output. Fork it explicitly.
    if transport is not None and hasattr(transport, 'outputs') and not hasattr(transport, 'fork'):
        raise ValueError('stateful transport must implement fork(role) for independent histories')
    timeline = []
    debug_sessions = []
    debug_contexts = {}
    debug_session = None
    requests = {'actor':0, 'debugger':0}
    model_call_budget_exhausted = False
    tokens = dict(prompt=0,completion=0,cached=0,reasoning=0)
    errors, warnings, calls = [], [], {}
    started = time.monotonic()
    clock = PhysicalBudget(budget_s,
        mode=resolve_budget_mode(budget_mode),
        wall_s=wall_budget_s or os.environ.get('ROBOHARNESS_PHYSICAL_WALL_BUDGET_S'))
    toolkit._budget_clock = clock
    status, code = 'completed', 0
    url = base_url.rstrip('/')
    if not url.endswith('/chat/completions'):
        url += '/chat/completions'
    def add(role, message, images=None):
        histories[role].add(message, images)
        row = dict(histories[role].recorded[-1], agent=role)
        if role == 'debugger':
            row['debug_session'] = debug_session
        timeline.append(row)
        (root/'messages.json').write_text(json.dumps(timeline,ensure_ascii=False,indent=2)+'\n')
        (root/'agents'/role/'messages.json').write_text(json.dumps(histories[role].recorded,ensure_ascii=False,indent=2)+'\n')
        if role == 'debugger' and debug_session:
            archive = root/'agents'/'debugger'/'sessions'/debug_session
            archive.mkdir(parents=True, exist_ok=True)
            (archive/'messages.json').write_text(json.dumps(histories[role].recorded,ensure_ascii=False,indent=2)+'\n')
    card_images = [(Path(path).name, Path(path).read_bytes()) for path in image_paths]
    add('actor',dict(role='system',content=ACTOR))
    add('actor',dict(role='user',content=prompt_text),card_images)
    workspace_updates = WorkspaceUpdates()
    previous = None
    no_calls = 0
    def left():
        return clock.remaining()
    def close_debugger_transport():
        closed = set()
        for context in debug_contexts.values():
            previous_transport = context['transport']
            if (previous_transport is posts['actor'] or id(previous_transport) in closed
                    or not hasattr(previous_transport, 'close')):
                continue
            closed.add(id(previous_transport))
            try:
                previous_transport.close()
            except Exception as exc:
                warnings.append('debugger transport cleanup: '+str(exc))
    try:
        _assert_main_available(toolkit)
        initial = toolkit.capture('initial scene')
        add('actor',dict(role='user',content=json.dumps(dict(initial_evidence=initial))))
        toolkit.branches.prewarm()
        while True:
            _assert_main_available(toolkit)
            if getattr(toolkit, "completion_claim", None):
                break
            if left() <= 0:
                status,code = 'timeout',None
                break
            # Stop promptly on native termination; retain the unchecked operation explicitly.
            external_end = bool(should_stop and should_stop())
            if external_end:
                if toolkit.pending and not toolkit.pending.get('judgment'):
                    toolkit.store.event('terminal_review_unavailable', operation=toolkit.pending['id'],
                                        reason='native environment ended; no further provider wait or motion')
                break
            # Every role/session/retry shares one hard request allowance. No
            # final handoff or reporting request may bypass the model-call cap.
            if sum(requests.values()) >= max_model_requests:
                model_call_budget_exhausted = True
                toolkit.turn_budget_exhausted = True
                break
            if len(toolkit.turns) >= (max_turns or 100) and (toolkit.role == 'actor' or toolkit.pending is None):
                toolkit.turn_budget_exhausted = True
                break
            role = toolkit.role
            if role == 'debugger' and previous != 'debugger':
                problem = toolkit.debugging.current()
                problem_id = problem['id']
                fresh = problem_id not in debug_contexts
                if fresh:
                    debug_session = f'session-{len(debug_sessions)+1:03d}'
                    session = dict(id=debug_session, problem_id=problem_id,
                                   operation=toolkit.pending['id'], entries=0)
                    debug_sessions.append(session)
                    debug_contexts[problem_id] = dict(session=session,
                        messages=[], recorded=[], delivered=set(),
                        transport=(transport.fork('debugger')
                            if transport is not None and hasattr(transport, 'fork')
                            else transport or httpx_transport(api_key)))
                context = debug_contexts[problem_id]
                session = context['session']
                debug_session = session['id']
                session['entries'] += 1
                (root/'agents'/'debugger'/'sessions.json').write_text(
                    json.dumps(debug_sessions,ensure_ascii=False,indent=2)+'\n')
                posts['debugger'] = context['transport']
                # Preserve the shared image counter/directory, so archived session
                # images stay unique and existing visualization URLs keep working.
                histories['debugger'].messages = context['messages']
                histories['debugger'].recorded = context['recorded']
                no_calls = 0
                if fresh:
                    add(role,dict(role='system',content=DEBUGGER))
                    add(role,dict(role='user',content=prompt_text),card_images)
                toolkit.store.event('debug_session_started' if fresh else 'debug_session_resumed',
                    session=debug_session, problem_id=problem_id, operation=toolkit.pending['id'])
            delivery = (toolkit.pending['id'], toolkit.pending.get('debug_request_sequence', 0)) if role == 'debugger' else None
            if role == 'debugger' and delivery not in context['delivered']:
                op = toolkit.pending
                rehearsal = op.get('kind') == 'rehearsal'
                label = 'Pre-action rehearsal request; candidate has NOT executed in main:\n' if rehearsal else 'Review this actual execution:\n'
                if session['entries'] > 1:
                    label = ('Continue the SAME local problem using the investigation below. '
                             'Retain prior diagnoses and trials; use this request\'s current main '
                             'observations/start, not old branch coordinates. Do not repeat '
                             'excluded trials or reset spent quotas.\n') + label
                # Only explicitly requested diagnostic records cross histories.
                # Main before/after captures stay on disk, not in every request.
                images = toolkit.operation_images(op) if op['actor'] != 'debugger' else None
                add(role,dict(role='user',content=label+json.dumps(op,ensure_ascii=False)), images)
                context['delivered'].add(delivery)
            if role == 'actor' and previous == 'debugger':
                add(role,dict(role='user',content='Debugger handoff:\n'+json.dumps(dict(
                    judgment=toolkit.last_judgment,
                    unresolved=getattr(toolkit, 'last_handoff', None),
                    reuse_arguments=(getattr(toolkit, 'last_handoff', None) or {}).get('reuse_arguments')),
                    ensure_ascii=False)))
                toolkit.last_handoff = None
            previous = role
            add(role, dict(role='user', content=(
                f'Shared model-call budget: limit={max_model_requests}, '
                f'used={sum(requests.values())}, '
                f'remaining={max_model_requests-sum(requests.values())} before this request. '
                'Actor, Debugger, repeated handoffs and request retries share this total. '
                'No additional model call is available after exhaustion.')))
            # Explicit, current state for both histories, including first debugger entry.
            add(role,dict(role='user',content='Current physical workspace:\n'+json.dumps(
                workspace_updates.next(role if role == 'actor' else debug_session,
                    toolkit.store.model_status()),ensure_ascii=False)))
            if role == 'debugger':
                trial_status = toolkit.debugging.trial_status()
                if context.get('trial_status') != trial_status:
                    add(role, dict(role='user', content='Current local trial receipts and allowance:\n'
                        + json.dumps(trial_status, ensure_ascii=False)))
                    context['trial_status'] = trial_status
            offered = toolkit.get_tools_spec()
            if external_end or len(toolkit.turns) >= (max_turns or 100):
                offered = [t for t in offered if t['name'] in ('handoff',)]
            body = dict(model=model,messages=histories[role].messages,
                        tools=openai_tools(offered),tool_choice='required',parallel_tool_calls=False)
            if temperature is not None:
                body['temperature']=temperature
            if max_tokens:
                body['max_tokens']=max_tokens
            body.update(extra_body or {})
            response = None
            for attempt in range(retries+1):
                _assert_main_available(toolkit)
                if sum(requests.values()) >= max_model_requests:
                    model_call_budget_exhausted = True
                    toolkit.turn_budget_exhausted = True
                    break
                if left() <= 0:
                    break
                requests[role] += 1
                request_started = time.monotonic()
                request_remaining = left()
                request_limit = min(request_remaining, request_timeout_s)
                try:
                    http,payload = posts[role](url,body,request_limit)
                except Exception as exc:
                    http,payload=0,str(exc)
                with (root/'openai_events.jsonl').open('a') as f:
                    f.write(json.dumps(dict(type='request',agent=role,
                        debug_session=debug_session if role == 'debugger' else None,
                        http=http,request=requests[role],
                        attempt=attempt+1,elapsed_s=time.monotonic()-request_started,
                        timeout_s=request_limit,remaining_before_s=(
                            None if clock.mode == 'unlimited' else request_remaining),
                        deadline_clipped=request_limit < request_timeout_s,
                        deadline_reason=clock.reason(),budget=clock.snapshot()))+'\n')
                # The client may die while waiting for a model response. Record
                # paid usage, but never execute that response against stale RGB.
                if http == 200 and isinstance(payload, dict):
                    usage = _usage_fields(payload.get('usage'))
                    for key in tokens:
                        tokens[key] += usage[key]
                try:
                    _assert_main_available(toolkit)
                except NativeClientUnavailable:
                    if http == 200 and isinstance(payload, dict) and payload.get('choices'):
                        returned = payload['choices'][0].get('message') or {}
                        saved = dict(role='assistant', content=returned.get('content') or '')
                        if returned.get('tool_calls'):
                            saved['tool_calls'] = returned['tool_calls']
                        add(role, saved)
                        toolkit.store.event('provider_response_not_executed',
                            reason='native client died during model request', agent=role)
                    raise
                # A late provider response must never launch another physical action.
                if left() <= 0:
                    break
                if http == 200 and isinstance(payload,dict) and payload.get('choices'):
                    response=payload
                    break
                error=f'{role}: HTTP {http}: {str(payload)[:500]}'
                if http not in (0,408,409,429) and http < 500:
                    errors.append(error)
                    break
                warnings.append(error)
                if sum(requests.values()) < max_model_requests:
                    time.sleep(max(0,min(2*(attempt+1),left())))
            if response is None:
                if sum(requests.values()) >= max_model_requests:
                    model_call_budget_exhausted = True
                    toolkit.turn_budget_exhausted = True
                if not errors:
                    errors.append('provider wait ended: '+clock.reason() if clock.reason()
                                  else 'provider retries exhausted')
                status,code=('timeout',None) if left() <= 0 else ('error',2)
                break
            message=response['choices'][0].get('message') or {}
            tool_calls=message.get('tool_calls') or []
            assistant=dict(role='assistant',content=message.get('content') or '')
            if tool_calls:
                assistant['tool_calls']=tool_calls
            add(role,assistant)
            decision = actor_reply_sections(assistant['content']) if role == 'actor' else None
            if role == 'actor' and not all(key in decision for key in ('observation', 'reasoning')):
                # Record a format miss without adding another model/robot turn.
                toolkit.store.event('actor_reply_format_warning',
                    missing=[key for key in ('observation', 'reasoning') if key not in decision])
            if not tool_calls:
                no_calls+=1
                if no_calls>=3:
                    errors.append('three replies without an executable tool call')
                    status,code='error',2
                    break
                add(role,dict(role='user',content='Use an available tool to continue inspection, recovery or task execution.'))
                continue
            no_calls=0
            images=[]
            for index,call in enumerate(tool_calls):
                fun=call.get('function',{})
                name=fun.get('name','')
                args,problem=_parse_arguments(fun.get('arguments'))
                if index or name not in {t['name'] for t in offered}:
                    from ...arms import ArmResult
                    result=ArmResult(dict(error='One tool per response; capability unavailable after role/phase switch.'))
                elif problem:
                    from ...arms import ArmResult
                    result=ArmResult(dict(error=problem))
                else:
                    with clock.guard(on_timeout):
                        if role == 'actor':
                            result=toolkit.execute_tool(name,args or {},decision=decision)
                        else:
                            result=toolkit.execute_tool(name,args or {})
                calls[name]=calls.get(name,0)+1
                add(role,dict(role='tool',tool_call_id=call['id'],content=tool_result_text(result)))
                images.extend(zip(result.result.get('images',[]),result.images))
                # Toolkit errors may be serialized as tool results. A dead main
                # simulator must still stop the loop; a dead branch is local.
                _assert_main_available(toolkit)
            if images:
                add(role,dict(role='user',content='Observed images for the preceding tool result, labeled by evidence ID.'),images)
    except NativeClientUnavailable as exc:
        status, code = 'infrastructure_error', 2
        errors.append(str(exc))
        toolkit.store.event('native_client_unavailable', error=str(exc), native_verdict_fabricated=False)
    finally:
        close_debugger_transport()
        _close_branch_resources(toolkit, clock, warnings)
        if status == 'timeout' and on_timeout:
            on_timeout()
        toolkit.discard_continuation('episode ended; no automatic resume across processes')
        toolkit.store.event('run_finished',status=status,requests=requests,unverified_operation=
                            toolkit.pending['id'] if toolkit.pending and not toolkit.pending.get('judgment') else None,
                            max_model_requests=max_model_requests,
                            model_call_budget_exhausted=model_call_budget_exhausted,
                            timeout_reason=clock.reason() if status == 'timeout' else None,
                            budget=clock.snapshot())
    return dict(runtime='physical-actor-debugger',status=status,returncode=code,
                completion_claim=getattr(toolkit, 'completion_claim', None),
                requests=sum(requests.values()),agent_requests=requests,debug_sessions=len(debug_sessions),tool_calls=calls,
                max_model_requests=max_model_requests,
                model_call_budget_exhausted=model_call_budget_exhausted,
                errors=errors,warnings=warnings,input_tokens=tokens['prompt'],output_tokens=tokens['completion'],
                cached_input_tokens=tokens['cached'],reasoning_tokens=tokens['reasoning'],
                total_tokens=tokens['prompt']+tokens['completion'],wall_s=time.monotonic()-started,
                timeout_reason=clock.reason() if status == 'timeout' else None,
                budget=clock.snapshot())
