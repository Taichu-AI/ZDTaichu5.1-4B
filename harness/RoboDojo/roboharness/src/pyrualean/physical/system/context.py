"""Lossless, append-only workspace updates for each independent role history."""
import copy
import re

from ...arms import ArmResult


def actor_reply_sections(text):
    """Read only provider-returned public text; never infer a physical verdict."""
    if not isinstance(text, str):
        return {}
    heading = re.compile(r'^[ \t]{0,3}(?:#{1,6}[ \t]+)?(?:\*\*|__)?'
                         r'(Observation|Reasoning|Action)(?:\*\*|__)?[ \t]*'
                         r'(?::|：|$)(?:\*\*|__)?[ \t]*(.*)$', re.I)
    sections, current, fenced = {}, None, False
    for line in text.splitlines():
        if line.lstrip().startswith(('```', '~~~')):
            fenced = not fenced
        match = None if fenced else heading.match(line)
        if match:
            current = match[1].lower()
            sections.setdefault(current, []).append(match[2])
        elif current:
            sections[current].append(line)
    return {key: '\n'.join(sections[key]).strip() for key in ('observation', 'reasoning')
            if key in sections and '\n'.join(sections[key]).strip()}


class WorkspaceUpdates:
    """Send a role one snapshot, then changed entries without editing its history.

    Revisions are delivery versions, not physics epochs: measurements, notes and
    repair publication can change workspace contents without moving the robot.
    Object entries are replaced whole, retaining independent state/xyz staleness.
    """
    _maps = ('objects', 'programs', 'skills', 'memory', 'functions')

    def __init__(self):
        self._states = {}
        self._revisions = {}

    def reset(self, role):
        """A new conversation needs its own initial snapshot, not another delta."""
        self._states.pop(role, None)
        self._revisions.pop(role, None)

    def next(self, role, state):
        current = copy.deepcopy(state)
        previous = self._states.get(role)
        base = self._revisions.get(role, 0)
        if previous is None:
            message = dict(mode='snapshot', revision=base+1, state=current)
        else:
            replace = {key: value for key, value in current.items()
                       if key not in self._maps and
                       (key not in previous or value != previous[key])}
            upsert, remove = {}, {}
            for key in self._maps:
                if key not in current:
                    continue
                old, new = previous.get(key), current[key]
                if not isinstance(old, dict) or not isinstance(new, dict):
                    if key not in previous or new != old:
                        replace[key] = new
                    continue
                changed = {name: row for name, row in new.items()
                           if name not in old or row != old[name]}
                removed = [name for name in old if name not in new]
                if changed:
                    upsert[key] = changed
                if removed:
                    remove[key] = removed
            message = dict(mode='delta', base_revision=base, revision=base+1,
                           replace=replace, upsert=upsert, remove=remove,
                           remove_fields=[key for key in previous if key not in current])
        # Do not alias mutable workspace data or the returned message.
        self._states[role] = copy.deepcopy(current)
        self._revisions[role] = base+1
        return message


def tool_result_text(result):
    """Keep tool output; deliver shared workspace only through its update stream.

    The toolkit archives the full result before this presentation step. Remove
    only the host-added top-level physical_state; a program's explicit returned
    value, stdout, branch state, errors, command receipts and image labels stay.
    Images are delivered separately by the runtime, so do not re-encode them
    merely to construct the text block.
    """
    value = {key: item for key, item in result.result.items() if key != 'physical_state'}
    from .feedback import BranchArmResult
    if isinstance(result, BranchArmResult):
        return BranchArmResult(value, branch_image_keys=result.branch_image_keys).content_blocks[0]['text']
    return ArmResult(value).content_blocks[0]['text']
