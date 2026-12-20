"""Local-problem ownership and explicit Debugger return contracts.

Problem identity uses execution lineage, not guesses about model prose. This
does not judge physical success or decide whether a global plan is feasible.
"""
import copy


class DebugProblems:
    def __init__(self, owner):
        self.owner = owner
        self.records = owner.store.data.setdefault('debug_problems', {})
        self.origins = {}

    def request(self, operation):
        owner = self.owner
        step = owner.robo._backend.env_steps()
        program = owner.store.data['programs'].get(operation['program'], {})
        problem_id = operation.get('debug_problem_id')
        inherited = program.get('debug_problem_id')
        if not problem_id and operation['program'] in self.records.get(inherited, {}).get('published_program_ids', []):
            problem_id = inherited
        if operation.get('kind') == 'rehearsal':
            # Revisions of the same named proposal/objective at an unchanged
            # start share a conversation; unrelated rehearsals remain separate.
            origin = ('rehearsal', step, operation['name'], operation['expected'])
        else:
            origin = ('repair', operation['id'], step)
        if problem_id not in self.records:
            problem_id = self.origins.get(origin)
        if problem_id is None or problem_id not in self.records:
            problem_id = f'problem-{len(self.records)+1:03d}'
            self.records[problem_id] = dict(id=problem_id, objective=operation['expected'],
                first_operation=operation['id'], requests=0, status='debugging', returns=[])
        self.origins[origin] = problem_id
        record = self.records[problem_id]
        record.update(status='debugging', operation=operation['id'],
                      starting_native_step=step, requests=record['requests']+1)
        operation.update(debug_problem_id=problem_id, debug_request_sequence=record['requests'])
        owner.store.event('debug_problem_requested', problem_id=problem_id,
                          operation=operation['id'], request=record['requests'],
                          starting_native_step=step)
        return record

    def current(self):
        operation = self.owner.pending
        problem_id = operation.get('debug_problem_id') if operation else None
        if problem_id not in self.records:
            return self.request(operation)
        return self.records[problem_id]

    def trial_status(self):
        """Read existing receipts only; no new render, branch, verdict or model call."""
        owner, operation = self.owner, self.owner.pending
        if owner.role != 'debugger' or not operation:
            return None
        problem = self.current()
        step = owner.robo._backend.env_steps()
        operations = {**owner.store.data['operations'], **owner.store.data.get('rehearsals', {})}
        origins = {key for key, value in operations.items()
                   if value.get('debug_problem_id') == problem['id']
                   and value.get('main_native_step') == step}
        origins.add(operation['id'])
        trials = []
        for key, record in owner.store.data['evidence'].items():
            value = record['value']
            if (record['kind'] not in ('branch_trial', 'branch_initialization_failure')
                    or record['epoch'] != owner.store.data['epoch']
                    or value.get('main_operation') not in origins):
                continue
            receipt = value.get('result') or {}
            trials.append(dict(evidence_id=key, trial=value.get('trial'),
                candidate_program_id=value.get('candidate_program_id'),
                candidate_executed=value.get('candidate_executed', bool(value.get('candidate_program_id'))),
                native_steps=value.get('native_steps', 0), paused=value.get('paused', False),
                execution_ok=value.get('execution_ok', False),
                error=str(value.get('error') or receipt.get('exception') or '')[:240]))
        branches = owner.branches
        used = branches.budgets.get(branches.budget_key(), 0)
        return dict(problem_id=problem['id'], starting_native_step=step,
            trials_used=used, trials_remaining=max(0, branches.max_trials-used),
            paused_branch_available=bool(branches.active and
                branches.active.get('kit') and branches.active['kit']._continuation),
            existing_trial_receipts=trials,
            guidance='Use existing receipts and branch_frame for completed trials. '
                     'Use sandbox_resume for a retained checkpoint; it does not replay. '
                     'record_point collects several observations in one completed trial. '
                     'Batch distinct independent candidates when useful; revisions depending '
                     'on observed outcomes remain sequential. Spent allowance is not restored '
                     'by reset or handoff; it is not evidence of physical impossibility.')

    def validate_return(self, args):
        """Reject incomplete public returns without losing the active trial.

        The model supplies the physical explanation; no keyword classifier or
        extra judge is used to invent one. Legacy direct host calls remain
        readable, while the live model uses the explicit public contract.
        """
        if not self.owner.require_model_annotations:
            return args.get('outcome', 'legacy_unresolved')
        outcome = args.get('outcome')
        if outcome not in ('needs_replan', 'infrastructure_blocked', 'budget_exhausted', 'no_repair_needed'):
            raise ValueError('handoff needs outcome=needs_replan, infrastructure_blocked, budget_exhausted or '
                             'no_repair_needed. Candidate code/parameter/IK corrections stay '
                             'with Debugger in this session; continue execute/sandbox_trial, '
                             'or publish_repair after a supported full local repair.')
        required = ('reason',)
        if outcome == 'needs_replan':
            required += ('tried', 'ruled_out', 'remaining_obstacle', 'change_required')
        elif outcome in ('infrastructure_blocked', 'budget_exhausted'):
            required += ('remaining_obstacle',)
        for name in required:
            if not isinstance(args.get(name), str) or not args[name].strip():
                raise ValueError(f'{outcome} requires nonempty {name}. Keep investigating '
                                 'within this Debugger session rather than returning an '
                                 'unfinished local parameter change to Actor.')
        if outcome == 'needs_replan' and not self.physical_trial_evidence():
            raise ValueError('needs_replan requires an actually executed independent physical trial '
                             'from this problem/start, not only an untested guess, code error, '
                             'zero-step IK rejection or initialization failure. Continue local '
                             'development; report infrastructure/budget blockers separately.')
        if outcome == 'budget_exhausted':
            branches = self.owner.branches
            used = branches.budgets.get(branches.budget_key(), 0)
            tool_limit = self.owner.max_turns
            if used < branches.max_trials and not (tool_limit is not None and len(self.owner.turns) >= tool_limit):
                raise ValueError('budget_exhausted needs an exhausted shared trial or tool allowance; '
                                 'remaining development is not a budget blocker.')
        return outcome

    def physical_trial_evidence(self):
        """Execution evidence only; the model must still explain the physical blocker."""
        operation = self.owner.pending
        problem_id = operation.get('debug_problem_id')
        requests = {**self.owner.store.data['operations'], **self.owner.store.data.get('rehearsals', {})}
        origins = {key for key, op in requests.items()
            if op.get('debug_problem_id') == problem_id and problem_id is not None
            and op.get('main_native_step') == self.owner.robo._backend.env_steps()}
        origins.add(operation['id'])
        return [key for key, row in self.owner.store.data['evidence'].items()
            if row['kind'] == 'branch_trial' and row['epoch'] == self.owner.store.data['epoch']
            and row['value'].get('main_operation') in origins
            and row['value'].get('main_native_steps_unchanged') is True
            and row['value'].get('candidate_executed') is not False
            and row['value'].get('native_steps', 0) > 0]

    def returned(self, value):
        record = self.current()
        record['status'] = value['outcome']
        record['returns'].append(copy.deepcopy(value))

    def published(self, program_id):
        record = self.current()
        record.update(status='repair_published', published_program_id=program_id)
        if program_id not in record.setdefault('published_program_ids', []):
            record['published_program_ids'].append(program_id)
        # If the exact repair has a meaningful failure in main, its execution
        # lineage resumes this problem with the new observed starting state.
        self.owner.store.data['programs'][program_id]['debug_problem_id'] = record['id']
        return record['id']
