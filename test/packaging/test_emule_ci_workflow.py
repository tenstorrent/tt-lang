# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import uuid

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


WORKFLOW = ".github/workflows/tt-lang-emule-inventory.yml"


def workflow_definition():
    return yaml.load((ROOT / WORKFLOW).read_text(), Loader=yaml.BaseLoader)


def workflow_step(name):
    return next(
        step
        for step in workflow_definition()["jobs"]["inventory"]["steps"]
        if step.get("name") == name
    )


@pytest.fixture(autouse=True)
def no_real_docker(tmp_path, monkeypatch):
    docker = tmp_path / "docker"
    docker.write_text("#!/bin/sh\necho unexpected-docker-invocation >&2\nexit 99\n")
    docker.chmod(0o755)
    df = tmp_path / "df"
    df.write_text(
        "#!/bin/sh\n"
        "echo 'Filesystem 1024-blocks Used Available Capacity Mounted'\n"
        "echo 'disk 20000000 1 19999999 1% /'\n"
    )
    df.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])


STEP_NAMES = [
    "Checkout the compiler revision",
    "Read the pinned emulator revision",
    "Free runner disk space",
    "Join tailnet",
    "Wait for Vault",
    "Get ephemeral GitHub token",
    "Validate the emulator source configuration",
    "Snapshot the runner temporary directory",
    "Checkout the pinned private source without retaining credentials",
    "Verify sources and absence of retained checkout credentials",
    "Revoke the GitHub token",
    "Leave tailnet",
    "Build the runner-local runtime image",
    "Allow the emulator's sparse memory reservations",
    "Run the compiler test inventory",
    "Report the public per-suite summary",
]
SECRET_STEPS = {
    "Validate the emulator source configuration",
    "Checkout the pinned private source without retaining credentials",
}
# The steps that use the Vault token: the two above, and the one that ends it.
TOKEN_STEPS = SECRET_STEPS | {"Revoke the GitHub token"}


def test_workflow_runs_only_merged_main_code_in_one_job():
    workflow = workflow_definition()
    assert workflow["on"] == {
        "push": {"branches": ["main"]},
        "workflow_dispatch": {},
    }
    # PR-authored code must never run next to the private source or credential.
    assert not {
        "pull_request",
        "pull_request_target",
        "workflow_call",
        "workflow_run",
        "merge_group",
    } & set(workflow["on"])
    assert workflow["permissions"] == {}
    assert workflow["concurrency"] == {
        "group": "tt-lang-emule-inventory-${{ github.ref }}",
        "cancel-in-progress": "false",
    }
    assert set(workflow["jobs"]) == {"inventory"}
    job = workflow["jobs"]["inventory"]
    assert job["if"] == (
        "github.repository == 'tenstorrent/tt-lang' && "
        "github.ref == 'refs/heads/main'"
    )
    # A literal environment: only it, restricted to main, holds the secret, and
    # OSPO's Vault token setup for this job names it.
    assert job["environment"] == "tt-lang-emule"
    assert job["runs-on"] == "ubuntu-24.04"
    # id-token lets the job log in to Vault; it gives no write access.
    assert job["permissions"] == {"contents": "read", "id-token": "write"}
    assert job["defaults"]["run"] == {"shell": "bash", "working-directory": "compiler"}
    assert not {"needs", "strategy", "continue-on-error", "services"} & set(job)
    steps = job["steps"]
    assert [step["name"] for step in steps] == STEP_NAMES
    # Only the clean-up steps run after a failure, outside compiler/, which
    # does not exist if its checkout failed.
    conditions = {step["name"]: step["if"] for step in steps if "if" in step}
    assert conditions == {
        "Revoke the GitHub token": "always() && steps.vault.outputs.GH_TOKEN != ''",
        "Leave tailnet": "always()",
        "Report the public per-suite summary": "always()",
    }
    for name in conditions:
        assert workflow_step(name)["working-directory"] == "${{ github.workspace }}"
    assert all("continue-on-error" not in step for step in steps)
    # Every step is bounded, and the bounds fit the job limit.
    assert sum(int(step["timeout-minutes"]) for step in steps) <= int(
        job["timeout-minutes"]
    )
    assert int(job["timeout-minutes"]) == 360


VAULT_TOKEN = "${{ steps.vault.outputs.GH_TOKEN }}"
TAILNET_VARIABLES = {"vars.TS_VAULT_OSPO_CLIENT_ID", "vars.TS_VAULT_OSPO_AUDIENCE"}


def test_token_and_secret_reach_only_the_steps_that_need_them():
    raw = (ROOT / WORKFLOW).read_text()
    found = re.findall(r"secrets\.[A-Za-z0-9_]+", raw)
    assert found == ["secrets.TTLANG_EMULE_SOURCE_REPOSITORY"] * 2
    # The Vault token reaches its steps through their own env, never the job's:
    # validation, checkout, and the revoke's condition and env.
    assert raw.count("steps.vault.outputs") == 4
    steps = workflow_definition()["jobs"]["inventory"]["steps"]
    for step in steps:
        text = yaml.safe_dump(step)
        assert ("secrets." in text) == (step["name"] in SECRET_STEPS), step["name"]
        assert ("steps.vault." in text) == (step["name"] in TOKEN_STEPS), step["name"]
    # Only OSPO's organization variables for joining its tailnet: a repository
    # variable is not masked in logs.
    assert set(re.findall(r"vars\.[A-Za-z0-9_]+", raw)) == TAILNET_VARIABLES
    for step in steps:
        uses_variables = "vars." in yaml.safe_dump(step)
        assert uses_variables == (step["name"] == "Join tailnet"), step["name"]
    for forbidden in (
        "github.token",
        "GITHUB_TOKEN",
        "upload-artifact",
        "download-artifact",
        "actions/cache",
        "cache-to",
        "cache-from",
        "docker push",
        "docker login",
        "docker/login",
        "packages:",
        "pull.sh",
    ):
        assert forbidden not in raw, forbidden


PRIVATE_CHECKOUT = "Checkout the pinned private source without retaining credentials"


def test_checkouts_are_pinned_and_keep_no_credentials():
    steps = workflow_definition()["jobs"]["inventory"]["steps"]
    # Besides OSPO's two Vault steps, only the public checkout uses an action.
    # Its output names the checked-out commit's subject, so the private source
    # is fetched by plain Git instead. Every action is pinned to a commit.
    actions = [step for step in steps if "uses" in step]
    assert [step["name"] for step in actions] == [
        "Checkout the compiler revision",
        "Join tailnet",
        "Get ephemeral GitHub token",
    ]
    public, tailnet, vault = actions
    assert re.fullmatch(r"actions/checkout@[0-9a-f]{40}", public["uses"])
    assert re.fullmatch(r"tailscale/github-action@[0-9a-f]{40}", tailnet["uses"])
    assert tailnet["with"] == {
        "oauth-client-id": "${{ vars.TS_VAULT_OSPO_CLIENT_ID }}",
        "audience": "${{ vars.TS_VAULT_OSPO_AUDIENCE }}",
        "tags": "tag:tt-gha-vault-ospo",
    }
    assert re.fullmatch(r"hashicorp/vault-action@[0-9a-f]{40}", vault["uses"])
    assert vault["id"] == "vault"
    settings = vault["with"]
    # The token stays out of the other steps' environment.
    assert settings["exportEnv"] == "false"
    # Vault refuses an OIDC token whose audience is not its own address.
    assert settings["url"] == settings["jwtGithubAudience"] == "${{ env.VAULT_URL }}"
    assert (settings["method"], settings["path"]) == ("jwt", "jwt-github")
    assert re.fullmatch(
        r"github/token/[a-z0-9-]+ token \| GH_TOKEN", settings["secrets"].strip()
    )
    assert public["with"] == {
        "ref": "${{ github.sha }}",
        "path": "compiler",
        "fetch-depth": "0",
        "persist-credentials": "false",
    }
    private = workflow_step(PRIVATE_CHECKOUT)
    assert private["env"] == {
        "SOURCE_READ_TOKEN": VAULT_TOKEN,
        "SOURCE_REPOSITORY": "${{ secrets.TTLANG_EMULE_SOURCE_REPOSITORY }}",
        "EMULATOR_SHA": "${{ steps.stack.outputs.emulator_sha }}",
    }
    # Inputs reach the script only through its environment, never its text.
    assert "${{" not in private["run"]
    validate = workflow_step("Validate the emulator source configuration")
    assert validate["env"] == {
        "SOURCE_READ_TOKEN": VAULT_TOKEN,
        "SOURCE_REPOSITORY": "${{ secrets.TTLANG_EMULE_SOURCE_REPOSITORY }}",
    }


def test_vault_token_comes_before_the_snapshot_and_is_used_while_valid():
    steps = workflow_definition()["jobs"]["inventory"]["steps"]
    names = [step["name"] for step in steps]
    vault = names.index("Get ephemeral GitHub token")
    # The snapshot must record whatever the Vault steps leave in RUNNER_TEMP.
    assert vault < names.index("Snapshot the runner temporary directory")
    # The Vault login lasts 15 minutes and the token at most 1 hour. The revoke,
    # the token's last use, ends within 15 minutes, even if every step in
    # between runs to its limit.
    last_use = names.index("Revoke the GitHub token")
    in_between = steps[vault + 1 : last_use + 1]
    assert sum(int(step["timeout-minutes"]) for step in in_between) < 15


def test_token_is_revoked_and_the_tailnet_left_before_the_build():
    verify = STEP_NAMES.index(
        "Verify sources and absence of retained checkout credentials"
    )
    # Right after the verification: a step between the snapshot and the
    # verification would leave its script in the runner temporary directory.
    assert STEP_NAMES[verify + 1 : verify + 4] == [
        "Revoke the GitHub token",
        "Leave tailnet",
        "Build the runner-local runtime image",
    ]
    revoke = workflow_step("Revoke the GitHub token")
    assert revoke["env"] == {"GH_TOKEN": VAULT_TOKEN}
    assert "${{" not in revoke["run"]
    assert "sudo tailscale logout" in workflow_step("Leave tailnet")["run"]


def test_revoke_sends_the_token_only_through_standard_input(tmp_path):
    record = tmp_path / "curl-record"
    curl = tmp_path / "curl"
    curl.write_text(
        "#!/bin/sh\n"
        f"printf '%s\\n' \"$@\" > '{record}.args'\n"
        f"cat > '{record}.stdin'\n"
    )
    curl.chmod(0o755)
    result = subprocess.run(
        [
            "bash",
            "-euo",
            "pipefail",
            "-c",
            workflow_step("Revoke the GitHub token")["run"],
        ],
        env={**os.environ, "GH_TOKEN": "ghs_TOKEN_SENTINEL"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    arguments = Path(f"{record}.args").read_text().splitlines()
    assert "TOKEN_SENTINEL" not in "".join(arguments) + result.stdout + result.stderr
    assert arguments[-1] == "https://api.github.com/installation/token"
    pairs = list(zip(arguments, arguments[1:]))
    assert ("-X", "DELETE") in pairs and ("-H", "@-") in pairs
    assert Path(f"{record}.stdin").read_text() == (
        "Authorization: Bearer ghs_TOKEN_SENTINEL\n"
    )


# Shaped like GitHub's stateless App token: ghs_, then parts with dots and
# dashes. Joined at run time so that secret scanners do not take this made-up
# value for a real token.
STATELESS_APP_TOKEN = "_".join(("ghs", "header.TOKEN_SENTINEL.signature-part"))


@pytest.mark.parametrize(
    "overrides,allowed",
    [
        ({}, True),
        ({"SOURCE_READ_TOKEN": ""}, False),
        ({"SOURCE_READ_TOKEN": "github_pat_TOKEN_SENTINEL\n"}, False),
        ({"SOURCE_READ_TOKEN": "ghs_TOKEN_SENTINEL"}, True),
        ({"SOURCE_READ_TOKEN": "ghs_TOKEN_SENTINEL\n"}, False),
        # GitHub's stateless App token: a ghs_-prefixed JWT, with dots and dashes.
        ({"SOURCE_READ_TOKEN": STATELESS_APP_TOKEN}, True),
        ({"SOURCE_READ_TOKEN": STATELESS_APP_TOKEN + "\n"}, False),
        ({"SOURCE_READ_TOKEN": STATELESS_APP_TOKEN.replace(".", " ", 1)}, False),
        ({"SOURCE_READ_TOKEN": "github_pat_TOKEN_SENTINEL.part"}, False),
        ({"SOURCE_READ_TOKEN": "ghp_TOKEN_SENTINEL"}, False),
        ({"SOURCE_READ_TOKEN": "gho_TOKEN_SENTINEL"}, False),
        ({"SOURCE_READ_TOKEN": "token github_pat_TOKEN_SENTINEL"}, False),
        ({"SOURCE_REPOSITORY": ""}, False),
        ({"SOURCE_REPOSITORY": "outsider/emulator"}, False),
        ({"SOURCE_REPOSITORY": "tenstorrent/"}, False),
        ({"SOURCE_REPOSITORY": "tenstorrent/runtime\ninjected"}, False),
        ({"SOURCE_REPOSITORY": "tenstorrent/runtime\n"}, False),
        ({"SOURCE_REPOSITORY": "tenstorrent/runtime;id"}, False),
        ({"SOURCE_REPOSITORY": "https://github.com/tenstorrent/runtime"}, False),
    ],
)
def test_source_configuration_is_validated_without_echoing_it(overrides, allowed):
    env = {
        "SOURCE_READ_TOKEN": "github_pat_TOKEN_SENTINEL",
        "SOURCE_REPOSITORY": "tenstorrent/runtime",
        **overrides,
    }
    result = subprocess.run(
        [
            "bash",
            "-euo",
            "pipefail",
            "-c",
            workflow_step("Validate the emulator source configuration")["run"],
        ],
        env={**os.environ, **env},
        capture_output=True,
        text=True,
    )
    assert (result.returncode == 0) is allowed
    output = result.stdout + result.stderr
    assert "TOKEN_SENTINEL" not in output
    assert "runtime" not in output and "outsider" not in output


def test_worker_accepts_the_hosted_invocation():
    run = workflow_step("Run the compiler test inventory")["run"]
    command = shlex.split(run.replace("\\\n", " "))
    assert command[:2] == ["python3", "scripts/emule-ci/worker.py"]
    spec = importlib.util.spec_from_file_location(
        "emule_ci_worker", ROOT / "scripts/emule-ci/worker.py"
    )
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    options = worker.arguments(command[2:])
    assert options.image == "$TTLANG_EMULE_IMAGE"
    assert options.worker == "inventory"
    assert str(options.output) == "$RUNNER_TEMP/emule-inventory"
    assert (options.cpus, options.memory_gib, options.disk_floor_gib) == (4, 12, 2)
    # The worker deadline ends before the step limit.
    assert options.timeout_seconds == 13200
    assert options.timeout_seconds < 60 * int(
        workflow_step("Run the compiler test inventory")["timeout-minutes"]
    )
    build = workflow_step("Build the runner-local runtime image")
    assert build["env"] == {
        "TTLANG_EMULE_BUILD_ONLY": "1",
        "TTLANG_EMULE_REBUILD": "1",
        "TTLANG_EMULE_RUNTIME_SOURCE_DIR": "${{ github.workspace }}/private-runtime",
        "DOCKER_BUILD_SUMMARY": "false",
        "DOCKER_BUILD_RECORD_UPLOAD": "false",
    }
    assert "--kill-after=30s 6540" in build["run"]
    assert 6540 + 30 < 60 * int(build["timeout-minutes"])


def test_memory_overcommit_is_set_just_before_the_worker():
    # The emulator reserves device memory larger than the hosted runner's RAM
    # and touches only a small part of it, so the runner must allow the
    # reservation; the worker's container memory limit bounds actual use.
    name = "Allow the emulator's sparse memory reservations"
    assert STEP_NAMES.index(name) + 1 == STEP_NAMES.index(
        "Run the compiler test inventory"
    )
    step = workflow_step(name)
    assert set(step) == {"name", "timeout-minutes", "run"}
    assert step["run"].strip().splitlines()[-1] == (
        "sudo sysctl -w vm.overcommit_memory=1"
    )


def test_stack_step_reads_exact_manifest_pin(tmp_path):
    output = tmp_path / "output"
    result = subprocess.run(
        [
            "bash",
            "-euo",
            "pipefail",
            "-c",
            workflow_step("Read the pinned emulator revision")["run"],
        ],
        cwd=ROOT,
        env={**os.environ, "GITHUB_OUTPUT": str(output)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    manifest = json.loads((ROOT / "config/tt-lang-emule-stack.json").read_text())
    assert output.read_text() == f"emulator_sha={manifest['emulator']['commit']}\n"


def run_step(name, env):
    # Like the runner, write the step script into RUNNER_TEMP and keep it there.
    script = Path(env["RUNNER_TEMP"]) / f"{uuid.uuid4()}.sh"
    script.write_text(workflow_step(name)["run"])
    return subprocess.run(
        ["bash", "-euo", "pipefail", str(script)],
        env={**os.environ, **env},
        capture_output=True,
        text=True,
    )


def private_source(tmp_path):
    """A local repository standing in for the private one, behind its URL."""
    work = tmp_path / "private-work"
    git = ["git", "-C", str(work), "-c", "user.name=CI", "-c", "user.email=ci@example"]
    subprocess.run(["git", "init", "-q", str(work)], check=True)
    (work / "runtime.txt").write_text("runtime\n")
    subprocess.run([*git, "add", "runtime.txt"], check=True)
    subprocess.run(
        [*git, "commit", "-q", "-m", "SUBJECT_SENTINEL names a private project"],
        check=True,
    )
    sha = subprocess.run(
        [*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    remote = tmp_path / "private.git"
    subprocess.run(["git", "clone", "-q", "--bare", str(work), str(remote)], check=True)
    # Helpers configured outside the step must never see the token.
    decoy = tmp_path / "decoy-helper-called"
    config = tmp_path / "gitconfig"
    config.write_text(
        f'[url "{remote.as_uri()}"]\n'
        "\tinsteadOf = https://github.com/tenstorrent/runtime.git\n"
        f"[credential]\n\thelper = \"!f() {{ touch '{decoy}'; }}; f\"\n"
        '[credential "https://github.com"]\n'
        f"\thelper = \"!f() {{ touch '{decoy}'; }}; f\"\n"
    )
    return sha, config, decoy


@pytest.mark.parametrize("pinned", [True, False])
def test_private_checkout_keeps_its_output_and_the_token_off_the_log(tmp_path, pinned):
    sha, config, decoy = private_source(tmp_path)
    workspace = tmp_path / "workspace"
    (workspace / "compiler").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(workspace / "compiler")], check=True)
    runner_temp = tmp_path / "runner-temp"
    runner_temp.mkdir()
    # Record every Git command line and, at the fetch, ask the configured
    # helpers for, store and erase credentials exactly as an HTTPS fetch would.
    real_git = shutil.which("git")
    commands = tmp_path / "git-commands"
    credentials = tmp_path / "git-credentials"
    wrapper = tmp_path / "bin/git"
    wrapper.parent.mkdir()
    wrapper.write_text(
        "#!/bin/sh\n"
        f"printf '%s\\n' \"$*\" >> '{commands}'\n"
        'case " $* " in *" fetch "*)\n'
        "  printf 'protocol=https\\nhost=github.com\\n\\n' |\n"
        f"    '{real_git}' credential fill >> '{credentials}' 2>&1\n"
        "  for action in approve reject; do\n"
        "    printf 'protocol=https\\nhost=github.com\\nusername=u\\npassword=p\\n\\n' |\n"
        f"      '{real_git}' credential $action >> '{credentials}' 2>&1\n"
        "  done;;\n"
        "esac\n"
        f"exec '{real_git}' \"$@\"\n"
    )
    wrapper.chmod(0o755)
    validated = tmp_path / "validated"
    python = tmp_path / "python3"
    python.write_text(f"#!/bin/sh\ntouch '{validated}'\n")
    python.chmod(0o755)
    env = {
        "PATH": f"{wrapper.parent}{os.pathsep}{os.environ['PATH']}",
        "GIT_CONFIG_GLOBAL": str(config),
        # Keep the developer's system helpers, such as a keychain, out of it.
        "GIT_CONFIG_NOSYSTEM": "1",
        "GITHUB_WORKSPACE": str(workspace),
        "RUNNER_TEMP": str(runner_temp),
        "SOURCE_READ_TOKEN": "github_pat_TOKEN_SENTINEL",
        "SOURCE_REPOSITORY": "tenstorrent/runtime",
        "EMULATOR_SHA": sha if pinned else "b" * 40,
    }
    # The steps run in the job's order, each script kept as the runner does.
    snapshot = run_step("Snapshot the runner temporary directory", env)
    assert snapshot.returncode == 0, snapshot.stderr
    result = run_step(PRIVATE_CHECKOUT, env)
    # The public log gets only the exit code.
    assert result.stderr == ""
    if pinned:
        assert result.returncode == 0
        assert result.stdout == "Private checkout: exit=0\n"
        head = subprocess.run(
            ["git", "-C", str(workspace / "private-runtime"), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        assert head.stdout.strip() == sha
        verify = run_step(
            "Verify sources and absence of retained checkout credentials", env
        )
        assert verify.returncode == 0, verify.stderr
        assert validated.exists()
    else:
        assert result.returncode != 0
        assert re.fullmatch(r"Private checkout: exit=[1-9][0-9]*\n", result.stdout)
    # Only the step's own helper sees the token: no other helper, command line
    # or config file.
    assert "password=github_pat_TOKEN_SENTINEL" in credentials.read_text()
    assert not decoy.exists()
    assert "TOKEN_SENTINEL" not in commands.read_text()
    git_config = workspace / "private-runtime/.git/config"
    assert "TOKEN_SENTINEL" not in git_config.read_text()
    assert "credential" not in git_config.read_text()
    log = runner_temp / "private-checkout.log"
    assert "TOKEN_SENTINEL" not in log.read_text()
    assert "SUBJECT_SENTINEL" not in result.stdout + log.read_text()


@pytest.mark.parametrize(
    "key",
    [
        None,
        "http.https://github.com/.extraheader",
        "credential.helper",
        "core.sshCommand",
        "include.path",
        "includeIf.gitdir:/runner/.path",
        "http.extraHeader",
        "url.https://x-access-token:AUTH_SENTINEL@github.com/.insteadOf",
        "remote-url",
        "runner-temp-leftover",
        # Expected files must be recorded in the snapshot, not appear after it.
        "unrecorded-checkout-log",
    ],
)
def test_retained_checkout_credentials_stop_before_source_execution(tmp_path, key):
    workspace = tmp_path / "workspace"
    runner_temp = tmp_path / "runner-temp"
    (runner_temp / "_runner_file_commands").mkdir(parents=True)
    for name in ("compiler", "private-runtime"):
        subprocess.run(["git", "init", "-q", str(workspace / name)], check=True)
    env = {"GITHUB_WORKSPACE": str(workspace), "RUNNER_TEMP": str(runner_temp)}
    snapshot = run_step("Snapshot the runner temporary directory", env)
    assert snapshot.returncode == 0, snapshot.stderr
    # Files written after the snapshot inside existing directories are not leftovers.
    (runner_temp / "_runner_file_commands/set_output_1").write_text("")
    if key == "runner-temp-leftover":
        (runner_temp / "git-credentials-0f1e2d3c.config").write_text("AUTH_SENTINEL")
    elif key == "unrecorded-checkout-log":
        (runner_temp / "private-checkout.log").write_text("checkout output")
    elif key == "remote-url":
        subprocess.run(
            ["git", "-C", str(workspace / "private-runtime"), "remote", "add"]
            + ["origin", "https://x-access-token:AUTH_SENTINEL@github.com/t/r.git"],
            check=True,
        )
    elif key:
        subprocess.run(
            ["git", "-C", str(workspace / "private-runtime"), "config", key]
            + ["AUTH_SENTINEL"],
            check=True,
        )
    marker = tmp_path / "validated"
    python = tmp_path / "python3"
    python.write_text(f"#!/bin/sh\ntouch '{marker}'\n")
    python.chmod(0o755)
    result = run_step(
        "Verify sources and absence of retained checkout credentials", env
    )
    assert (result.returncode == 0) == (key is None), result.stderr
    assert marker.exists() == (key is None)
    output = result.stdout + result.stderr
    assert "AUTH_SENTINEL" not in output and "git-credentials" not in output


def test_missing_runner_temp_snapshot_fails_closed(tmp_path):
    workspace = tmp_path / "workspace"
    for name in ("compiler", "private-runtime"):
        subprocess.run(["git", "init", "-q", str(workspace / name)], check=True)
    marker = tmp_path / "validated"
    python = tmp_path / "python3"
    python.write_text(f"#!/bin/sh\ntouch '{marker}'\n")
    python.chmod(0o755)
    result = run_step(
        "Verify sources and absence of retained checkout credentials",
        {"GITHUB_WORKSPACE": str(workspace), "RUNNER_TEMP": str(tmp_path)},
    )
    assert result.returncode != 0
    assert not marker.exists()


@pytest.mark.parametrize(
    "available_kib,exit_code", [(1, 0), (3000000, 0), (3000000, 7)]
)
def test_build_preserves_failures_and_checks_disk_before_launch(
    tmp_path, available_kib, exit_code
):
    marker = tmp_path / "build-started"
    timeout = tmp_path / "timeout"
    timeout.write_text(
        f"#!/bin/sh\ntouch '{marker}'\n"
        "echo BUILD_SENTINEL\necho BUILD_SENTINEL >&2\n"
        f"exit {exit_code}\n"
    )
    timeout.chmod(0o755)
    df = tmp_path / "df"
    df.write_text(
        "#!/bin/sh\n"
        "echo 'Filesystem 1024-blocks Used Available Capacity Mounted'\n"
        f"echo 'disk 4000000 1 {available_kib} 1% /'\n"
    )
    df.chmod(0o755)
    result = subprocess.run(
        [
            "bash",
            "-euo",
            "pipefail",
            "-c",
            workflow_step("Build the runner-local runtime image")["run"],
        ],
        env={**os.environ, "RUNNER_TEMP": str(tmp_path)},
        capture_output=True,
        text=True,
    )
    expected = exit_code if available_kib >= 2097152 else 1
    assert result.returncode == expected
    assert marker.exists() == (available_kib >= 2097152)
    assert f"Runtime build: exit={expected} seconds=" in result.stdout
    # The build output stays in a runner-local file.
    assert "BUILD_SENTINEL" not in result.stdout + result.stderr
    log = tmp_path / "runtime-build.log"
    assert (log.exists() and log.read_text()) == (
        available_kib >= 2097152 and "BUILD_SENTINEL\nBUILD_SENTINEL\n"
    )


PREFLIGHT_FAILURE = {
    "schema_version": 1,
    "status": "failed",
    "stages": {"preflight": {"exit_code": 22, "seconds": 3.5}},
    "failure_reason": "range_lockstep_api_missing",
    "samples": [{"private": "/private/host/path"}],
}


@pytest.mark.parametrize(
    "summary,returncode",
    [
        (None, 0),
        (PREFLIGHT_FAILURE, 0),
        ({"schema_version": 1, "status": "Traceback /private/path"}, 2),
    ],
)
def test_report_step_publishes_only_the_validated_summary(
    tmp_path, summary, returncode
):
    runner_temp = tmp_path / "runner"
    (runner_temp / "emule-inventory").mkdir(parents=True)
    # The step runs from the workspace, which holds the compiler checkout.
    (tmp_path / "compiler").symlink_to(ROOT)
    step_summary = tmp_path / "step-summary.md"
    if summary:
        (runner_temp / "emule-inventory/summary.json").write_text(json.dumps(summary))
    result = subprocess.run(
        [
            "bash",
            "-euo",
            "pipefail",
            "-c",
            workflow_step("Report the public per-suite summary")["run"],
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "RUNNER_TEMP": str(runner_temp),
            "GITHUB_STEP_SUMMARY": str(step_summary),
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode == returncode, result.stderr
    published = step_summary.read_text() if step_summary.exists() else ""
    assert "/private" not in published + result.stdout + result.stderr
    if returncode:
        # An invalid summary appends nothing; pipefail fails the step.
        assert published == ""
        return
    assert published == result.stdout
    if summary:
        assert "Preflight failure: `range_lockstep_api_missing`" in published
        assert "Stage `preflight`: exit 22, 4 s" in published
        assert "no validated summary" in published
        assert "| Suite |" not in published
    else:
        assert "produced no summary" in published


def test_inline_workflow_shell_syntax():
    for job in workflow_definition()["jobs"].values():
        for step in job["steps"]:
            if "run" in step:
                subprocess.run(["bash", "-n"], input=step["run"], text=True, check=True)
