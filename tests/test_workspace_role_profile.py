from utils.user_history_store import (
    RESUME_SOURCE_CONVERSATION,
    RESUME_SOURCE_PROJECT,
    UNSET_ROLE_NAME,
    create_empty_candidate_state,
    list_workspace_projects,
    normalize_workspace_state,
    resolve_candidate_state,
)


def make_conversation(conversation_id, updated_at, role_name="", score=0, finished=False):
    state = create_empty_candidate_state()
    state["interview_state"]["target_role"] = role_name
    state["interview_score"] = score
    state["interview_finished"] = finished
    return {
        "id": conversation_id,
        "name": conversation_id,
        "updated_at": updated_at,
        "state": state,
    }


def make_workspace(conversations):
    return {
        "workspace_version": 2,
        "active_project_id": "project-1",
        "active_conversation_id": conversations[0]["id"],
        "projects": [
            {
                "id": "project-1",
                "name": "旧项目",
                "conversations": conversations,
            }
        ],
    }


def test_old_project_role_is_backfilled_from_latest_interview_snapshot():
    workspace = normalize_workspace_state(
        make_workspace(
            [
                make_conversation("new", "2026-02-02T10:00:00", "Agent 开发"),
                make_conversation("old", "2026-01-01T10:00:00", "后端开发"),
            ]
        )
    )

    assert workspace["projects"][0]["role_name"] == "Agent 开发"


def test_old_project_without_role_snapshot_uses_unset_placeholder():
    workspace = normalize_workspace_state(make_workspace([make_conversation("empty", "")]))

    assert workspace["projects"][0]["role_name"] == UNSET_ROLE_NAME


def test_legacy_conversation_resume_becomes_an_override():
    legacy_conversation = make_conversation("legacy", "")
    legacy_conversation["state"].pop("resume_source")
    legacy_conversation["state"]["resume_text"] = "旧简历"
    legacy_conversation["state"]["resume_filename"] = "legacy.pdf"

    workspace = normalize_workspace_state(make_workspace([legacy_conversation]))

    state = workspace["projects"][0]["conversations"][0]["state"]
    assert state["resume_source"] == RESUME_SOURCE_CONVERSATION
    assert state["resume_filename"] == "legacy.pdf"


def test_project_resume_is_inherited_and_conversation_override_is_preserved():
    workspace = normalize_workspace_state(make_workspace([make_conversation("new", "")]))
    project = workspace["projects"][0]
    conversation = project["conversations"][0]
    project["resume_text"] = "项目默认简历"
    project["resume_filename"] = "default.pdf"

    inherited = resolve_candidate_state(project, conversation)
    assert inherited["resume_text"] == "项目默认简历"
    assert inherited["resume_source"] == RESUME_SOURCE_PROJECT

    conversation["state"].update(
        {
            "resume_text": "会话覆盖简历",
            "resume_filename": "override.pdf",
            "resume_source": RESUME_SOURCE_CONVERSATION,
        }
    )
    overridden = resolve_candidate_state(project, conversation)
    assert overridden["resume_text"] == "会话覆盖简历"
    assert overridden["project_resume_filename"] == "default.pdf"


def test_project_summary_exposes_profile_and_latest_finished_score():
    workspace = normalize_workspace_state(
        make_workspace(
            [
                make_conversation("new", "2026-02-02T10:00:00", "前端开发", 92, True),
                make_conversation("old", "2026-01-01T10:00:00", "前端开发", 68, True),
            ]
        )
    )

    summary = list_workspace_projects(workspace)[0]
    assert summary["role_name"] == "前端开发"
    assert summary["latest_score"] == 92
