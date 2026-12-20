"""Distinguish finished orchestration from valid outcomes for every branch."""


def campaign_completion(source_issues, diagnosis, branches):
    issues = []
    if source_issues:
        issues.append(dict(stage="actor", evidence=source_issues))
    if diagnosis and diagnosis.get("status") == "infrastructure_error":
        issues.append(dict(stage="judge", reason=diagnosis.get("reason")))
    for branch in branches:
        result = branch.get("result", {})
        unavailable = branch.get("status") == "skipped_unavailable_boundary"
        if (
            unavailable
            or result.get("infrastructure_error")
            or result.get("native_verified") is not True
            or result.get("restore_verified") is not True
        ):
            issues.append(
                dict(
                    stage="debugger",
                    route=branch.get("route"),
                    attempt=branch.get("attempt"),
                    boundary=branch.get("boundary"),
                    reason=branch.get("reason")
                    or result.get("infrastructure_error")
                    or "unverified branch outcome",
                    attempted=result.get("attempted", not unavailable),
                )
            )
    status = (
        "infrastructure_error"
        if source_issues
        else "partial_infrastructure"
        if issues
        else "completed"
    )
    return dict(
        status=status, infrastructure_issues=issues, all_attempts_verified=not issues
    )
