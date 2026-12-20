"""Describe controller faults without claiming an object's physical outcome."""


def execution_issue(commands):
    """Classify recorded execution, not the words in an agent's explanation.

    A zero-step IK rejection supports local target replanning. It does not
    establish that earlier actions in the same program had no physical effect.
    """
    prefix_steps = 0
    for index, command in enumerate(commands):
        receipt = command.get('summary') or {}
        failed = (not command.get('ok', True) or command.get('error') or
                  receipt.get('ik_error') or receipt.get('blocked') or
                  receipt.get('execution_status') == 'native_transport_unavailable')
        if failed:
            error_type = str(command.get('error') or '').partition(':')[0].rsplit('.', 1)[-1]
            if (error_type == 'NativeClientUnavailable' or
                    receipt.get('execution_status') == 'native_transport_unavailable'):
                return dict(
                    kind='native_transport_unavailable', command_index=index,
                    tool=command.get('tool'), preceding_native_steps=prefix_steps,
                    failed_command_native_steps=None,
                    last_acknowledged_native_steps=command.get('env_steps'),
                    execution_outcome='unknown_or_unobserved', scene_available=False,
                    retry_same_command=False, physical_outcome_verified=False,
                    recommendation='This is an infrastructure failure, not evidence that the '
                        'physical strategy failed. Stop using this unavailable scene; cached '
                        'RGB cannot verify the action. Do not resend the uncertain command. '
                        'Only a newly initialized, validated independent branch may run another '
                        'trial within the existing budget. If the main scene is unavailable, '
                        'the episode requires infrastructure recovery, not physical debugging.',
                    scope='Earlier acknowledged effects remain recorded. A cached zero step '
                        'delta does not prove that the unacknowledged command did not execute.',
                    object_outcome='unknown; unavailable transport provides no physical evidence')
            zero_step_ik = bool(receipt.get('ik_error') and
                command.get('env_steps') == 0 and
                receipt.get('steps_used') in (None, 0))
            zero_step_preflight = bool(
                receipt.get('execution_status') == 'pre_dispatch_rejected' and
                command.get('env_steps') == 0 and receipt.get('steps_used') in (None, 0))
            target_rejected = zero_step_ik or zero_step_preflight
            return dict(
                kind='motion_target_rejected' if target_rejected else 'motion_execution_stopped',
                command_index=index, tool=command.get('tool'),
                target={key:value for key,value in (command.get('kwargs') or {}).items()
                        if key in ('xyz', 'arm', 'quat', 'pitch', 'yaw', 'roll', 'path', 'gripper', 'plan_id')},
                receipt={key:value for key,value in receipt.items() if key in (
                    'ik_error', 'blocked', 'note', 'steps_used', 'dist_to_target_m',
                    'orientation_error_deg', 'final_xyz', 'path', 'execution_status', 'reason')},
                failed_command_native_steps=command.get('env_steps'),
                preceding_native_steps=prefix_steps,
                recommendation=(
                    'The role executing this program should directly correct the explicit '
                    'target/orientation/route from the receipt. Use a motion-checking tool '
                    'only when tools.catalog lists it, such as tools.check_motion. '
                    'Do not request Debugger or a physical sandbox solely for a zero-step '
                    'pre-dispatch rejection. Actor may choose another task-plan action when this target '
                    'cannot be used; only a separate unresolved physical-effect question '
                    'warrants physical diagnosis.'
                    if target_rejected else
                    'Inspect the current physical effect. Use Debugger for unresolved '
                    'contact, grasp, retention or other object-effect failures.'),
                scope='Earlier commands may already have changed the scene. Preserve their '
                      'observed results; do not replay completed release/grasp actions just '
                      'to repair a later move. Remaining code is not assumed executed.',
                object_outcome='not established by this controller receipt')
        steps = command.get('env_steps')
        if isinstance(steps, (int, float)) and steps > 0:
            prefix_steps += steps
    return None
