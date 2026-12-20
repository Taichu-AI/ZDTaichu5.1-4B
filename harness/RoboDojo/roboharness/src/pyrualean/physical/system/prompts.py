"""English runtime prompts aligned with the reviewed Chinese Actor draft.

API/operating knowledge is shared. Only role instructions and execution boundaries
vary; Debugger has no mandatory public prose format.
"""
from importlib.resources import files
from ..perception_mode import mode_api


def _read(name):
    return files('pyrualean').joinpath('knowledge', name).read_text(encoding='utf-8').strip()


RULES = _read('physical_common_rules.md')
API = mode_api(_read('physical_api_reference.md'))
VERIFICATION = _read('physical_task_verification.md')
ACTOR_ROLE = _read('physical_actor_role.md')
ACTOR_INTRO, ACTOR_EXECUTION = ACTOR_ROLE.split('## 6. Observation after program execution', 1)
COMMON = '\n\n'.join((RULES, API, VERIFICATION))
ACTOR = '\n\n'.join((RULES, ACTOR_INTRO.strip(), API,
    '## 6. Observation after program execution'+ACTOR_EXECUTION, VERIFICATION))

# Same APIs and numerical operating knowledge, without Actor-only routing/format.
DEBUGGER_API = API.replace(
    "Put visual judgments in this reply's Observation, not a separate judging or bookkeeping call.",
    'Explain useful visual findings naturally while doing the work; no separate judging or bookkeeping call is needed.'
).replace(
    "On completion, Actor receives receipts and RGB without an extra judge model call. Controller errors stop subsequent commands, retain partial before/after evidence, and return for Actor's observation and debugging decision.",
    'Independent trial execution returns receipts and RGB to you. Controller errors stop subsequent commands and retain partial before/after evidence for diagnosis.'
).replace(
    'Images and results reach the model after the function returns.',
    'Images and results reach you when a function returns or an independent trial yields a checkpoint.'
).replace(
    'images are seen only after return.',
    'images are seen only after return or a branch checkpoint.'
).replace(
    'See section 6 for observation timing.',
    'See section 6 for independent-trial records and pauses.'
)
DEBUGGER_VERIFICATION = VERIFICATION.replace(
    'Call complete once the task appears satisfied; do not wait for an online success flag.',
    'Report the supported local repair to Actor; Actor checks full task completion. Do not wait for an online success flag.'
)
DEBUGGER = '\n\n'.join((RULES, _read('physical_debugger_role.md'), DEBUGGER_API,
    _read('physical_debugger_execution.md'), DEBUGGER_VERIFICATION))
