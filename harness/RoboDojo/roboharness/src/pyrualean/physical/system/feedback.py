"""Keep public branch handles available when diagnostic receipts are large.

Full receipts remain in ArmResult.result and the existing evidence archive.
Only the Physical branch tool's serialized model feedback is compacted.
"""
import json
from ...arms import ArmResult, MAX_TEXT_CHARS

_FRAME_USAGE = ('tools.branch_frame(evidence_id, image_name): choose image_name from '
                'branch_image_keys, not attached-view labels such as branch_0.')

_FIELDS = ('role', 'next_role', 'status', 'scope', 'trial', 'candidate_name', 'candidate_index', 'evidence_id',
           'candidate_program_id', 'request', 'main_operation', 'main_epoch',
           'purpose', 'paused', 'execution_ok', 'candidate_executed',
           'native_steps', 'total_debug_native_steps', 'main_native_steps_unchanged',
           'trials_used', 'trials_remaining', 'parallelism')
_RESULT_FIELDS = ('operation', 'program_id', 'before', 'after', 'paused',
                  'execution_ok', 'native_steps', 'error', 'exception',
                  'stdout', 'stderr')


def _scalar(value):
    return value is None or isinstance(value, (str, int, float, bool))



_PRIVATE_NAMES = {'snapshot', 'scene_snapshot', 'system_state', 'physical_state',
                  'particle_state', 'particle_positions', 'particles', 'object_gt',
                  'rigid_gt', 'ground_truth', 'contact_cache', 'native_private_state'}


_PUBLIC_ROW_FIELDS = set(_FIELDS) | {'images', 'result', 'segments', 'initialization',
    'initial_alignment', 'limitations', 'candidate_overview', 'candidates',
    'budget_accounting', 'budget', 'decision', 'observation_review',
    'checkpoint', 'execution_issue', 'error', 'exception'}


def _public_receipt(value, *, row=False):
    if isinstance(value, dict):
        return {key: _public_receipt(item) for key, item in value.items()
                if (not row or key in _PUBLIC_ROW_FIELDS)
                and str(key).lower() not in _PRIVATE_NAMES
                and not str(key).lower().startswith(('private_', 'particle_', 'gt_'))
                and not str(key).lower().endswith('_gt')}
    if isinstance(value, (list, tuple)):
        return [_public_receipt(item) for item in value]
    return value


def _bounded_diagnostic(value, limit=2000):
    public = _public_receipt(value)
    text = json.dumps(public, ensure_ascii=False, separators=(',', ': '), default=str)
    if len(text) <= limit:
        return public
    return {'excerpt': text[:max(0, limit-64)], 'truncated': True}


def _error(value):
    if isinstance(value, str):
        return value[:1000]
    if isinstance(value, dict):
        return {key: str(value[key])[:1000] for key in ('type', 'message')
                if key in value and _scalar(value[key])}
    return value if _scalar(value) else None


def public_branch_summary(row, diagnostic_limit=2000):
    """Explicit public metadata only; never copy arbitrary state/snapshot trees."""
    out = {key: row[key] for key in _FIELDS if key in row and _scalar(row[key])}
    for key in ('error', 'exception'):
        if row.get(key) is not None:
            out[key] = _error(row[key])
    images = row.get('images')
    if isinstance(images, dict):
        # These exact keys are accepted by tools.branch_frame(evidence_id, key).
        out['images'] = list(images)
        out['branch_image_keys'] = list(images)
        out['branch_frame_usage'] = _FRAME_USAGE
    elif isinstance(images, list):
        out['images'] = [name for name in images if isinstance(name, str)]
    state = row.get('physical_state')
    if isinstance(state, dict):
        out['physical_state'] = {key: state[key] for key in ('epoch', 'latest_operation')
                                 if key in state and _scalar(state[key])}
        out['physical_state']['recent_evidence'] = [key for key in state.get('recent_evidence', [])
                                                   if isinstance(key, str)]
    result = row.get('result')
    if isinstance(result, dict):
        out['result'] = {key: (result[key][:min(1000, diagnostic_limit)] if isinstance(result[key], str)
                              and key in ('stdout', 'stderr', 'error', 'exception')
                              else result[key])
                         for key in _RESULT_FIELDS
                         if key in result and _scalar(result[key])}
        for key in ('error', 'exception'):
            if result.get(key) is not None:
                out['result'][key] = _error(result[key])
        end = result.get('execution_end')
        if isinstance(end, dict):
            out['result']['execution_end'] = {key: end[key] for key in
                ('cause', 'native_step', 'native_step_limit', 'native_environment_done')
                if key in end and _scalar(end[key])}
        for key in (('value', 'checkpoint', 'execution_issue') if diagnostic_limit else ()):
            if key in result:
                out['result'][key] = _bounded_diagnostic(result[key], diagnostic_limit)
        operation = result.get('operation')
        if isinstance(operation, dict) and diagnostic_limit:
            out['result']['operation'] = {key: _bounded_diagnostic(operation[key], min(1000, diagnostic_limit))
                for key in ('id', 'program', 'complete', 'checkpoint', 'continuation_status')
                if key in operation}
            commands = operation.get('commands')
            if isinstance(commands, list) and commands:
                out['result']['operation']['last_command'] = _bounded_diagnostic(commands[-1], diagnostic_limit)
    for key in ('checkpoint', 'execution_issue'):
        if key in row and diagnostic_limit:
            out[key] = _bounded_diagnostic(row[key], diagnostic_limit)
    initialization = row.get('initialization')
    if isinstance(initialization, dict):
        out['initialization'] = {key: initialization[key]
            for key in ('method', 'replay_steps', 'max_replay_steps', 'replay_limit_config')
            if key in initialization and _scalar(initialization[key])}
    alignment = row.get('initial_alignment')
    if isinstance(alignment, dict) and isinstance(alignment.get('accepted'), bool):
        out['initial_alignment'] = {'accepted': alignment['accepted']}
    return out


class BranchArmResult(ArmResult):
    """Physical single/resume/batch feedback; generic coding output is unchanged."""

    def __init__(self, result, images=None, *, branch_image_keys=None):
        super().__init__(result, [] if images is None else images)
        self.branch_image_keys = branch_image_keys

    @property
    def content_blocks(self):
        original = json.dumps(self.result, indent=2, ensure_ascii=False, default=str)
        if len(original) <= MAX_TEXT_CHARS:
            if self.branch_image_keys is None:
                return super().content_blocks
            small = dict(self.result, branch_image_keys=self.branch_image_keys,
                         branch_frame_usage=_FRAME_USAGE)
            text = json.dumps(small, indent=2, ensure_ascii=False, default=str)
            if len(text) <= MAX_TEXT_CHARS:
                return ArmResult(small, self.images).content_blocks
        for diagnostic_limit in (2000, 1000, 500, 250, 128, 0):
            summary = public_branch_summary(self.result, diagnostic_limit)
            if self.branch_image_keys is not None:
                summary['branch_image_keys'] = self.branch_image_keys
                summary['branch_frame_usage'] = _FRAME_USAGE
            candidates = self.result.get('candidates')
            if isinstance(candidates, list):
                summary['candidates'] = [public_branch_summary(row, diagnostic_limit) for row in candidates
                                         if isinstance(row, dict)]
                overview = self.result.get('candidate_overview')
                if isinstance(overview, list):
                    # Requested image labels identify the actual attached images.
                    labels = {row.get('candidate_name'): row.get('requested_images', [])
                              for row in overview if isinstance(row, dict)}
                    for row in summary['candidates']:
                        row['requested_images'] = [name for name in labels.get(
                            row.get('candidate_name'), []) if isinstance(name, str)]
            if len(json.dumps(summary, ensure_ascii=False, separators=(',', ': '), default=str)) < MAX_TEXT_CHARS - 256:
                break
        summary['details_compacted'] = True
        summary['details'] = '[truncated]'
        summary['full_result_archived'] = True
        # Do not invoke ArmResult's character cut on required metadata. Even an
        # extreme image-key list must stay valid JSON and retain exact handles;
        # this exception does not increase the generic 20k detail allowance.
        detail = json.dumps(_public_receipt(self.result, row=True), ensure_ascii=False,
                            separators=(',', ': '), default=str)
        summary['detail_excerpt'] = ''
        def encode():
            return json.dumps(summary, ensure_ascii=False, separators=(',', ': '), default=str)
        text = encode()
        if len(text) <= MAX_TEXT_CHARS:
            # JSON string escaping counts toward the public 20k text limit.
            low, high = 0, len(detail)
            while low < high:
                middle = (low + high + 1) // 2
                summary['detail_excerpt'] = detail[:middle]
                if len(encode()) <= MAX_TEXT_CHARS:
                    low = middle
                else:
                    high = middle - 1
            summary['detail_excerpt'] = detail[:low]
            text = encode()
        blocks = ArmResult({}, self.images).content_blocks
        blocks[0]['text'] = text
        return blocks
