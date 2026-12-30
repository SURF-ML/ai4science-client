"""Thin HTTP client for the ai4science API.

Every method here maps directly to one ai4science endpoint:
``submit`` -> POST /api/v2/jobs when ``runtime=`` is given, otherwise
POST /ephemeral-job or POST /ray-job (selected via ``container=``, as
before); ``logs``/``read_log`` -> GET /logs/{job_id} or
GET /api/v2/jobs/{id}/logs; ``results`` -> GET /results/{job_id} or
GET /api/v2/jobs/{id}/results; and (for artifacts=...)
``_upload_artifacts`` -> POST /artifacts.

Which API a job id belongs to is visible in the id itself: Slurm job ids
(old endpoints) are numeric, /api/v2 job ids are 32-character UUIDs.

Request/response shapes live in schemas.py; error types live in
exceptions.py -- this file is HTTP plumbing only.
"""

from __future__ import annotations

import codecs
import os
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Literal

import requests

from .exceptions import (
    Ai4ScienceAPIError,
    Ai4ScienceConnectionError,
    Ai4ScienceError,
    Ai4ScienceJobFailedError,
    Ai4ScienceTimeoutError,
    ArtifactNotFoundError,
)
from .native_mlflow import NativeMlflow
from .schemas import (
    JobResult,
    JobSubmitRequest,
    JobSubmitResponse,
    JobSubmitV2Request,
    JobV2,
    QuantumRequest,
    RayJobSubmitRequest,
    SlurmResourceConfig,
)
from .script_builder import RESULT_END, RESULT_START, build_script, is_download_url

TERMINAL_STATUSES = ("completed", "failed")

# Job types of the original endpoints (container= without runtime=).
Container = Literal["ephemeral", "ray"]
# How a job runs, for /api/v2/jobs (runtime=).
Runtime = Literal["apptainer", "eessi", "ray"]

_ENDPOINT_BY_CONTAINER: dict[Container, str] = {
    "ephemeral": "/ephemeral-job",
    "ray": "/ray-job",
}


def _is_v2(job_id: str) -> bool:
    """/api/v2 job ids are UUIDs; the original endpoints use Slurm job ids."""
    return not str(job_id).isdigit()


def _trailing_partial_match_len(text: str, needle: str) -> int:
    """Length of the longest suffix of text that is also a prefix of
    needle (excluding a full match). Used to detect "the marker string
    has started arriving but isn't complete yet" at the very end of a
    streamed buffer -- the classic streaming-substring-search problem.
    """
    for length in range(min(len(text), len(needle) - 1), 0, -1):
        if text.endswith(needle[:length]):
            return length
    return 0


def _display_text(raw_log: str) -> str:
    """Turn raw log text into what a user should actually see while
    streaming: the result marker block (base64-encoded JSON) replaced
    with a decoded, human-readable line.

    Must be stable under growth: for any raw_log and any longer raw_log
    that starts with it, _display_text(longer) must start with
    _display_text(shorter). This is what lets streaming diff the
    *display* text incrementally, the same way it diffs raw text --
    see _new_chunk. Concretely:
    - No (complete or partial) RESULT_START yet -> return raw_log
      unchanged.
    - RESULT_START (even just a partial trailing fragment of it)
      present but RESULT_END not yet -> hide everything from that
      point onward (don't show partial base64, or a half-arrived
      marker string itself, mid-poll).
    - Both present -> replace the whole marker block with one decoded
      line; anything after RESULT_END (e.g. "Job Finished...") is kept.
    - If the block's content isn't valid base64/JSON, fall back to
      showing it raw rather than silently hiding real output.
    """
    start_idx = raw_log.find(RESULT_START)
    if start_idx == -1:
        # No complete RESULT_START yet -- but the tail of raw_log might
        # be a partial fragment of it (e.g. mid-poll). Hide that too.
        partial_len = _trailing_partial_match_len(raw_log, RESULT_START)
        return raw_log[: len(raw_log) - partial_len]
    end_idx = raw_log.find(RESULT_END)
    if end_idx == -1:
        # Marker block started but hasn't fully arrived -- hide the
        # partial block rather than show incomplete base64 gibberish.
        return raw_log[:start_idx]
    block_end = end_idx + len(RESULT_END)
    encoded = raw_log[start_idx + len(RESULT_START) : end_idx].strip()
    try:
        import base64
        import json

        decoded = json.loads(base64.b64decode(encoded).decode("utf-8"))
        replacement = f"[result received: {decoded!r}]"
    except Exception:
        # Don't hide real content behind a decoding bug -- show it raw.
        replacement = raw_log[start_idx:block_end]
    return raw_log[:start_idx] + replacement + raw_log[block_end:]


def _new_chunk(full_text: str | None, seen_len: int) -> tuple[str, int]:
    """Pure helper: given the full current log text and how much of it
    was already seen, return (new_portion, new_seen_len).

    This is what makes client-side "streaming" possible without any
    server changes: /logs/{job_id} always returns the whole log, so we
    just diff against what we already printed.
    """
    if not full_text or len(full_text) <= seen_len:
        return "", seen_len
    return full_text[seen_len:], len(full_text)


def _raise_for_response(resp: requests.Response, *, action: str) -> None:
    """Convert a failed HTTP response into an Ai4ScienceAPIError carrying
    the server's own `detail` message (the API returns plain
    {"detail": "..."} on every error -- see the ai4science-poc error
    handling), instead of letting requests.HTTPError's generic
    "500 Server Error: ..." text be the only thing callers see.
    """
    if resp.ok:
        return
    detail: str | None = None
    try:
        body = resp.json()
        if isinstance(body, dict):
            detail = body.get("detail")
    except ValueError:
        # Response wasn't JSON -- fall back to raw text below.
        pass
    message = f"{action} failed: {detail or resp.text or resp.reason}"
    raise Ai4ScienceAPIError(message, status_code=resp.status_code, detail=detail)


def _request(method: str, url: str, *, action: str, **kwargs: Any) -> requests.Response:
    """Wrap a single requests call: network-level failures (DNS, connection
    refused/reset, timeout) become Ai4ScienceConnectionError; HTTP error
    responses become Ai4ScienceAPIError via _raise_for_response. A
    successful response is returned as-is for the caller to parse.
    """
    try:
        resp = requests.request(method, url, **kwargs)
    except requests.Timeout as e:
        raise Ai4ScienceConnectionError(f"{action} timed out contacting {url}") from e
    except requests.ConnectionError as e:
        raise Ai4ScienceConnectionError(f"{action} could not reach {url}: {e}") from e
    _raise_for_response(resp, action=action)
    return resp


class Ai4ScienceJob:
    """A handle to a submitted job. Returned by ``Ai4ScienceClient.submit``.

    Deliberately platform-agnostic: /logs/{job_id} and /results/{job_id}
    are shared routes that don't distinguish ephemeral from Ray jobs, so
    the same handle type works for both regardless of which container=
    a job was submitted with.
    """

    def __init__(
        self,
        client: "Ai4ScienceClient",
        job_id: str,
        *,
        runtime: str | None = None,
        container: str | None = None,
        slurm_job_id: int | None = None,
        mlflow_run_id: str | None = None,
    ):
        self.job_id = job_id
        self._client = client
        # From the submit response of a tracked job; not known for a handle
        # made later with Ai4ScienceClient.job().
        self.mlflow_run_id = mlflow_run_id
        # Set for jobs submitted with runtime= (/api/v2/jobs); for the
        # original endpoints job_id already is the Slurm job id.
        self.runtime = runtime
        self.container = container
        self.slurm_job_id = slurm_job_id if _is_v2(job_id) else int(job_id)

    def logs(self) -> str | None:
        """Return the current log text, or None if not available yet."""
        return self._client.logs(self.job_id)

    def read_log(self, offset: int = 0) -> tuple[bytes, int]:
        """Log bytes from `offset` on, and the offset to continue from.
        See Ai4ScienceClient.read_log."""
        return self._client.read_log(self.job_id, offset)

    def results(self) -> JobResult:
        """Return the current parsed status/result (may still be 'running')."""
        return self._client.results(self.job_id)

    def tracking_run(self) -> dict[str, Any]:
        """The MLflow run of this job (submitted with track=True). See
        Ai4ScienceClient.tracking_run. With an MLflow login on the client,
        read from MLflow itself, which needs this handle from submit()."""
        if self._client.mlflow_token:
            # shortcut: the run id is only in the submit response, so a handle
            # from job() has none; store it with the job when that is needed.
            if not self.mlflow_run_id:
                raise Ai4ScienceError(
                    "This job's MLflow run is only known to the handle that "
                    "submit() returned (submitted with track=True)."
                )
            return self._client._native().run(self.mlflow_run_id)
        # MLflow runs are tagged with the Slurm job id.
        return self._client.tracking_run(str(self.slurm_job_id or self.job_id))

    def wait(
        self,
        interval: int | None = None,
        timeout: int = 3600,
        stream: bool = False,
        on_log: Callable[[str], None] | None = None,
    ) -> JobResult:
        """Block until the job reaches a terminal status, then return results.

        interval defaults to the client's configured interval (see
        Ai4ScienceClient's interval= / Ai4ScienceConfig.interval) when
        not given explicitly.

        If stream=True, print (or call on_log with) new log output as it
        appears, each time we poll. Each poll fetches only the bytes after
        what was already read (?offset=), see Ai4ScienceClient.wait.

        Raises
        ------
        Ai4ScienceTimeoutError
            If the job hasn't reached a terminal status within `timeout`.
        Ai4ScienceConnectionError, Ai4ScienceAPIError
            Propagated from the underlying /logs and /results polling.
        """
        return self._client.wait(
            self.job_id, interval=interval, timeout=timeout, stream=stream, on_log=on_log
        )



    def __repr__(self) -> str:
        if self.runtime:
            return f"Ai4ScienceJob(job_id={self.job_id!r}, runtime={self.runtime!r})"
        return f"Ai4ScienceJob(job_id={self.job_id!r})"


class Ai4ScienceClient:
    """Client for an ai4science deployment.

    Any of base_url/user/token/interval left as None falls back to the
    environment (AI4SCIENCE_BASE_URL / SLURM_USER / SLURM_TOKEN /
    AI4SCIENCE_POLL_INTERVAL -- see .env.example; a local .env file is
    loaded automatically via config.py). Pass explicit values to skip
    the environment entirely -- no .env file or env vars are required
    if you supply base_url/user/token yourself. The MLflow login (below)
    falls back to its environment variables either way.

    Parameters
    ----------
    base_url : str | None
        e.g. "https://ai4science.dev.sdp.surf.nl". Falls back to
        AI4SCIENCE_BASE_URL if not given.
    user, token : str | None
        SLURM credentials. Fall back to SLURM_USER / SLURM_TOKEN if not
        given.
    interval : int | None
        Default poll interval in seconds, used by wait()/run() whenever
        a call doesn't specify its own interval. Falls back to
        AI4SCIENCE_POLL_INTERVAL (or 10 if that's also unset).
    logins : dict[str, tuple[str, str]] | None
        Your (user, token) on clusters other than the server's default,
        by catalog name, e.g. {"snellius": ("jdoe", token)}. Jobs with
        runtime= can then run there (cluster= / tier=); a cluster you
        have no login for is never picked. user/token above stay your
        login on the default cluster.
    mlflow_token, mlflow_username : str | None
        Your own login on the deployment's MLflow server, so a tracked job
        (track=True, runtime="apptainer" or the default container) can log
        to its run itself. A token alone is sent as a bearer token; with
        mlflow_username (which may differ from your Slurm user) it is the
        password of a username/password login. Fall back to
        MLFLOW_TRACKING_USERNAME + MLFLOW_TRACKING_PASSWORD, else
        MLFLOW_TRACKING_TOKEN: the names the mlflow library reads itself,
        so the same .env also works for your own mlflow calls. Never sent
        for untracked, ray or eessi jobs.

    Raises
    ------
    ValueError
        If base_url/user/token can't be resolved from arguments or the
        environment. This one stays a plain ValueError rather than an
        Ai4ScienceError, since it's a local configuration mistake, not
        anything the API was involved in.
    """

    def __init__(
        self,
        base_url: str | None = None,
        user: str | None = None,
        token: str | None = None,
        interval: int | None = None,
        logins: dict[str, tuple[str, str]] | None = None,
        mlflow_token: str | None = None,
        mlflow_username: str | None = None,
    ):
        if base_url is None or user is None or token is None or interval is None:
            # Importing here (not at module load) triggers config.py's
            # automatic .env loading only if/when it's actually needed --
            # e.g. never, if the caller passed everything explicitly.
            from . import config as _config  # noqa: F401, PLC0415

            base_url = base_url or os.environ.get("AI4SCIENCE_BASE_URL")
            user = user or os.environ.get("SLURM_USER")
            token = token or os.environ.get("SLURM_TOKEN")
            if interval is None:
                interval = int(os.environ.get("AI4SCIENCE_POLL_INTERVAL", "10"))
        if mlflow_token is None:
            # Always consulted: these are the mlflow library's own variables,
            # often set for it rather than in this client's .env.
            # shortcut: a login set for another MLflow server is taken too and
            # sent with tracked jobs; read AI4SCIENCE_-prefixed names once
            # users commonly run their own MLflow next to this one.
            env_user = mlflow_username or os.environ.get("MLFLOW_TRACKING_USERNAME")
            env_password = os.environ.get("MLFLOW_TRACKING_PASSWORD")
            if env_user and env_password:
                mlflow_username, mlflow_token = env_user, env_password
            else:
                mlflow_token = os.environ.get("MLFLOW_TRACKING_TOKEN")
        missing = [
            name
            for name, value in [("base_url", base_url), ("user", user), ("token", token)]
            if not value
        ]
        if missing:
            raise ValueError(
                f"Missing required value(s): {', '.join(missing)}. Pass them "
                "explicitly, or set AI4SCIENCE_BASE_URL / SLURM_USER / "
                "SLURM_TOKEN (env vars or a .env file -- see .env.example)."
            )
        self.base_url = base_url.rstrip("/")
        self.user = user
        self.token = token
        self.default_interval = interval
        self.logins = dict(logins or {})
        self.mlflow_token = mlflow_token or None
        self.mlflow_username = mlflow_username if self.mlflow_token else None
        self._native_mlflow: NativeMlflow | None = None

    def _native(self) -> NativeMlflow:
        """Reads straight from MLflow with your login; the server says where
        it is and which name prefixes are yours (asked once)."""
        if self._native_mlflow is None:
            resp = _request(
                "GET",
                f"{self.base_url}/api/v1/mlflow/config",
                action="Fetching the MLflow configuration",
                params={"user": self.user},
                timeout=15,
            )
            self._native_mlflow = NativeMlflow(
                resp.json(), self.mlflow_username, self.mlflow_token or ""
            )
        return self._native_mlflow

    def _mlflow_login(self, track: bool) -> dict[str, str | None]:
        """The MLflow login fields of a submission: only a tracked job's
        run is reachable with it, so other jobs never carry it."""
        if not track:
            return {}
        return {
            "mlflow_token": self.mlflow_token,
            "mlflow_username": self.mlflow_username,
        }

    def _auth_headers(self) -> dict[str, str]:
        """Slurm credentials sent on every job read (/logs, /results, the
        MLflow run) and on artifact upload. The server uses them to check
        that the job belongs to this user, or that an upload is for this
        user's own prefix -- the same credentials as submission, no extra
        API key."""
        return {"X-Slurm-User": self.user, "X-Slurm-Token": self.token}

    def _upload_artifacts(self, artifacts: dict[str, str]) -> dict[str, str]:
        """Upload each local file to POST /artifacts, return
        {name: presigned download URL}, or {name: S3 key} for an older
        server that returns no URL.

        The server holds the only S3 credentials in this whole flow --
        this client never constructs an S3 client or sees a bucket name.
        Every local path is checked to exist *before* any upload starts,
        so a typo'd path fails fast and clearly rather than partway
        through a batch of uploads.

        Independent of container= -- artifact upload is purely
        client-side and doesn't depend on which endpoint the script
        eventually runs against; a download URL works the same in every
        job type.

        Raises
        ------
        ArtifactNotFoundError
            If a local path doesn't exist or isn't a readable file.
        Ai4ScienceConnectionError, Ai4ScienceAPIError
            If the upload itself fails.
        """
        for name, local_path in artifacts.items():
            if not os.path.isfile(local_path):
                raise ArtifactNotFoundError(name, local_path)

        resolved: dict[str, str] = {}
        for name, local_path in artifacts.items():
            with open(local_path, "rb") as f:
                resp = _request(
                    "POST",
                    f"{self.base_url}/artifacts",
                    action=f"Artifact upload ('{name}')",
                    params={"user": self.user},
                    headers=self._auth_headers(),
                    files={"file": (os.path.basename(local_path), f)},
                    timeout=60,
                )
            body = resp.json()
            resolved[name] = body.get("download_url") or body["artifact_key"]
        return resolved

    def submit(
        self,
        python_script: str,
        dependencies: list[str] | None = None,
        hf_token: str | None = None,
        resources: SlurmResourceConfig | None = None,
        tier: str | None = None,
        cluster: str | None = None,
        container: str | None = None,
        track: bool = False,
        experiment_name: str | None = None,
        runtime: Runtime | None = None,
        modules: list[str] | None = None,
        qpu: str | None = None,
        simulate: bool = False,
    ) -> Ai4ScienceJob:
        """Submit a raw script string. Returns immediately.

        runtime : "apptainer", "ray" or "eessi" (optional)
            Submits through /api/v2/jobs; the returned job's id is a UUID.
            "apptainer" runs python_script in the system container,
            "ray" runs it as the driver of a Ray cluster (as
            container="ray" below), "eessi" runs it with EESSI software
            modules (pass modules=, not dependencies=). With runtime=,
            container= optionally names the image ("base" for apptainer,
            "ray" for ray, nothing for eessi -- the defaults); other
            images are not supported yet. With runtime=, tier/cluster
            route across every cluster you can log in to (see logins=
            on the client); without them the job goes to the server's
            default cluster.

            Without runtime=, everything works exactly as before:

        container : an image reference -- bring your own container
            e.g. "cr.surf.nl/group/project/image:tag" (or "...@sha256:<digest>").
            The job fetches that image on the cluster (cached per user) and
            runs python_script in it instead of the base image; implies
            runtime="apptainer", so it goes through /api/v2/jobs. The image
            needs python3 (and pip, for dependencies=). Only registries the
            server allows are accepted (cr.surf.nl). A private image needs a
            one-time login on Snellius:
                apptainer registry login --username <user> docker://cr.surf.nl

        container : "ephemeral" (default) or "ray"
            "ephemeral" posts to /ephemeral-job and runs python_script
            as a single process. "ray" posts to /ray-job: the server
            bootstraps a live, multi-node Ray cluster first, then runs
            python_script as the driver against it -- your script can
            call ray.init(address="auto") directly, no need to start
            Ray itself. For "ray", resources.nodes controls cluster
            size (head + nodes-1 workers); the rest of `resources`
            describes what's requested on EACH node, not totals.

        resources : optional overrides for cpus/memory/time/partition/gpu
            (per-node, when container="ray"). Unset fields (or omitting
            this entirely) use the server's defaults for that job type.

        tier, cluster : optional auto-tier-routing controls, ephemeral
            only. tier="auto" (or a real tier id) estimates resource
            needs from dependencies/python_script and routes to the
            smallest-fitting cluster; cluster pins a specific one
            directly. Both default to None -- omitting them submits to
            the server's single configured SLURM cluster, unchanged
            from before this existed. Passing either with
            container="ray" raises ValueError: auto-tier-routing isn't
            wired up server-side for /ray-job.

        track, experiment_name : optional MLflow experiment tracking.
            track=False (default) is a no-op. Set track=True to have
            the server start an MLflow run for this job, tagged by its
            job_id; experiment_name picks which MLflow experiment it
            lands in (server picks a fallback name if omitted). Works
            with both container="ephemeral" and container="ray". Read
            the run back with job.tracking_run(), and an experiment's
            runs with runs().

        qpu, simulate : a hybrid quantum-HPC job (optional)
            qpu names a QPU (see qpus()); the job holds it for its whole
            run, so its circuits never wait in a queue one by one. With
            simulate=True it runs on that QPU's simulator instead, with
            the same code: test there first. Implies runtime="apptainer".
            In the job, `import ai4s_quantum` and use
            ai4s_quantum.sampler(): the QPU or its simulator.

        Note: this method's contract is unchanged by artifacts support --
        by the time a script reaches here, any artifacts have already
        been uploaded and baked into python_script by run()/the decorator.
        Call build_script(..., artifacts=...) yourself first if you want
        artifact support via this lower-level method.

        Raises
        ------
        ValueError
            If tier or cluster is given with container="ray", if
            modules= is given without runtime="eessi", or if
            container= is not "ephemeral"/"ray" without runtime=.
        Ai4ScienceConnectionError
            If the ai4science API is unreachable.
        Ai4ScienceAPIError
            If the API rejects the submission (bad credentials, invalid
            resource request, etc.) -- carries the server's detail message.
        """
        if simulate and qpu is None:
            raise ValueError("simulate= needs qpu=: which QPU to simulate.")
        if qpu is not None:
            if runtime not in (None, "apptainer"):
                raise ValueError("qpu= runs with runtime='apptainer'.")
            runtime = "apptainer"
        if runtime is None and container and "/" in container:
            # An image reference: bring your own container, via /api/v2/jobs.
            runtime = "apptainer"
        if runtime is not None:
            return self._submit_v2(
                JobSubmitV2Request(
                    runtime=runtime,
                    container=container,
                    script=python_script,
                    dependencies=dependencies or [],
                    modules=modules or [],
                    resources=resources,
                    hf_token=hf_token,
                    track=track,
                    experiment_name=experiment_name,
                    **self._mlflow_login(track and runtime == "apptainer"),
                    user=self.user,
                    token=self.token,
                    cluster=cluster,
                    tier=tier,
                    logins={
                        name: {"user": user, "token": token}
                        for name, (user, token) in self.logins.items()
                    },
                    quantum=(
                        QuantumRequest(qpu=qpu, simulate=simulate) if qpu else None
                    ),
                )
            )
        if modules:
            raise ValueError("modules= needs runtime='eessi'.")
        container = container or "ephemeral"
        if container not in _ENDPOINT_BY_CONTAINER:
            raise ValueError(
                f"container={container!r} is not a job type. Use "
                "container='ephemeral' or 'ray', or pass runtime= "
                "('apptainer', 'ray' or 'eessi')."
            )
        if container == "ray":
            if tier is not None or cluster is not None:
                raise ValueError(
                    "tier/cluster are not supported with container='ray' -- "
                    "auto-tier-routing is only wired up server-side for "
                    "/ephemeral-job. Omit both, or use container='ephemeral'."
                )
            request: JobSubmitRequest | RayJobSubmitRequest = RayJobSubmitRequest(
                dependencies=dependencies or [],
                python_script=python_script,
                user=self.user,
                token=self.token,
                hf_token=hf_token,
                resources=resources,
                track=track,
                experiment_name=experiment_name,
            )
        else:
            request = JobSubmitRequest(
                dependencies=dependencies or [],
                python_script=python_script,
                user=self.user,
                token=self.token,
                hf_token=hf_token,
                resources=resources,
                tier=tier,
                cluster=cluster,
                track=track,
                experiment_name=experiment_name,
                **self._mlflow_login(track),
            )

        endpoint = _ENDPOINT_BY_CONTAINER[container]  # type: ignore[index]
        resp = _request(
            "POST",
            f"{self.base_url}{endpoint}",
            action="Job submission" if container == "ephemeral" else "Ray job submission",
            json=request.model_dump(exclude_none=True),
            timeout=30,
        )
        submitted = JobSubmitResponse.model_validate(resp.json())
        return Ai4ScienceJob(
            self, str(submitted.job_id), mlflow_run_id=submitted.mlflow_run_id
        )

    def _submit_v2(self, request: JobSubmitV2Request) -> Ai4ScienceJob:
        """POST /api/v2/jobs."""
        resp = _request(
            "POST",
            f"{self.base_url}/api/v2/jobs",
            action=f"Job submission ({request.runtime})",
            json=request.model_dump(exclude_none=True),
            timeout=30,
        )
        job = JobV2.model_validate(resp.json())
        return Ai4ScienceJob(
            self,
            job.id,
            runtime=job.runtime,
            container=job.container,
            slurm_job_id=job.slurm_job_id,
            mlflow_run_id=job.mlflow_run_id,
        )

    def _job_url(self, job_id: str, what: str) -> str:
        """URL of a job's logs/results, for either kind of job id."""
        if _is_v2(job_id):
            return f"{self.base_url}/api/v2/jobs/{job_id}/{what}"
        return f"{self.base_url}/{what}/{job_id}"

    def _get(self, url: str, *, action: str, **kwargs: Any) -> requests.Response:
        """A job read: GET with the Slurm read headers; network failures
        become Ai4ScienceConnectionError. The caller checks the status."""
        try:
            return requests.get(url, headers=self._auth_headers(), timeout=15, **kwargs)
        except requests.Timeout as e:
            raise Ai4ScienceConnectionError(f"{action} timed out") from e
        except requests.ConnectionError as e:
            raise Ai4ScienceConnectionError(
                f"Could not reach {self.base_url} for: {action}: {e}"
            ) from e

    def read_log(self, job_id: str, offset: int = 0) -> tuple[bytes, int]:
        """Log bytes from `offset` on, and the offset to ask for next time.

        Returns (b"", offset) while the log doesn't exist yet. Only new
        bytes cross the network (?offset=, X-Next-Offset). An older server
        that ignores ?offset= returns the whole log; that is detected (no
        X-Next-Offset header) and sliced here, so the result is the same.

        Raises
        ------
        Ai4ScienceConnectionError, Ai4ScienceAPIError
            For any failure other than "not ready yet" (404).
        """
        action = f"Fetching logs for job {job_id}"
        resp = self._get(
            self._job_url(job_id, "logs"), action=action, params={"offset": offset}
        )
        if resp.status_code == 404:
            return b"", offset
        _raise_for_response(resp, action=action)
        next_offset = resp.headers.get("X-Next-Offset")
        if next_offset is not None:
            return resp.content, int(next_offset)
        full = resp.content
        return full[offset:], max(len(full), offset)

    def logs(self, job_id: str) -> str | None:
        """GET /logs/{job_id} (or /api/v2/jobs/{id}/logs for a UUID).
        Returns None if the log isn't available yet (404).

        Shared across container types -- this route doesn't distinguish
        job type.

        Raises
        ------
        Ai4ScienceConnectionError, Ai4ScienceAPIError
            For any failure other than "not ready yet" (404).
        """
        try:
            resp = requests.get(
                self._job_url(job_id, "logs"),
                headers=self._auth_headers(),
                timeout=15,
            )
        except requests.Timeout as e:
            raise Ai4ScienceConnectionError(f"Fetching logs for job {job_id} timed out") from e
        except requests.ConnectionError as e:
            raise Ai4ScienceConnectionError(
                f"Could not reach {self.base_url} to fetch logs for job {job_id}: {e}"
            ) from e
        if resp.status_code == 404:
            return None
        _raise_for_response(resp, action=f"Fetching logs for job {job_id}")
        return resp.text

    def results(self, job_id: str) -> JobResult:
        """GET /results/{job_id} (or /api/v2/jobs/{id}/results for a UUID).
        Returns a 'status: unknown' placeholder if not ready.

        Shared across container types -- this route doesn't distinguish
        job type.

        Raises
        ------
        Ai4ScienceConnectionError, Ai4ScienceAPIError
            For any failure other than "not ready yet" (404).
        """
        try:
            resp = requests.get(
                self._job_url(job_id, "results"),
                headers=self._auth_headers(),
                timeout=15,
            )
        except requests.Timeout as e:
            raise Ai4ScienceConnectionError(
                f"Fetching results for job {job_id} timed out"
            ) from e
        except requests.ConnectionError as e:
            raise Ai4ScienceConnectionError(
                f"Could not reach {self.base_url} to fetch results for job {job_id}: {e}"
            ) from e
        if resp.status_code == 404:
            return JobResult(job_id=job_id, status="unknown")
        _raise_for_response(resp, action=f"Fetching results for job {job_id}")
        body = resp.json()
        if _is_v2(job_id):  # /api/v2 calls the job's id "id"
            body = {**body, "job_id": body.pop("id", job_id)}
        return JobResult.model_validate(body)

    def wait(
        self,
        job_id: str,
        interval: int | None = None,
        timeout: int = 3600,
        stream: bool = False,
        on_log: Callable[[str], None] | None = None,
    ) -> JobResult:
        """Poll /results/{job_id} until a terminal status or timeout.

        interval defaults to self.default_interval when not given.

        If stream=True, also fetch the log each round and print (or call
        on_log with) only the new text since the last poll. Only new bytes
        are fetched (read_log, ?offset=), so a long log isn't downloaded
        again on every poll. The raw result marker block is never shown --
        once it fully arrives, it's replaced with one decoded,
        human-readable line.

        Shared across container types -- this route doesn't distinguish
        job type.

        Raises
        ------
        Ai4ScienceTimeoutError
            If the job hasn't reached a terminal status within `timeout`.
        Ai4ScienceConnectionError, Ai4ScienceAPIError
            Propagated from logs()/results() -- a transient network
            blip during polling is not swallowed or retried silently;
            it surfaces immediately rather than waiting out the full
            timeout on a dead connection.
        """
        interval = self.default_interval if interval is None else interval
        on_log = on_log or (lambda text: print(text, end="", flush=True))
        # Log bytes are fetched incrementally; a UTF-8 character split over
        # two fetches is held back by the decoder until it is complete.
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        raw_text = ""
        offset = 0
        seen_len = 0

        def show_new_output() -> None:
            nonlocal raw_text, offset, seen_len
            data, offset = self.read_log(job_id, offset)
            raw_text += decoder.decode(data)
            chunk, seen_len = _new_chunk(_display_text(raw_text), seen_len)
            if chunk:
                on_log(chunk)

        elapsed = 0
        while elapsed < timeout:
            if stream:
                show_new_output()
            result = self.results(job_id)
            if result.status in TERMINAL_STATUSES:
                if stream:
                    show_new_output()
                return result
            time.sleep(interval)
            elapsed += interval
        raise Ai4ScienceTimeoutError(
            f"job {job_id} did not reach a terminal status within {timeout}s "
            f"(last known status: {result.status if 'result' in locals() else 'unknown'})"
        )

    def run(
        self,
        func: Callable,
        *args: Any,
        dependencies: list[str] | None = None,
        artifacts: dict[str, str] | None = None,
        hf_token: str | None = None,
        interval: int | None = None,
        timeout: int = 3600,
        stream: bool = False,
        on_log: Callable[[str], None] | None = None,
        resources: SlurmResourceConfig | None = None,
        tier: str | None = None,
        cluster: str | None = None,
        container: str | None = None,
        track: bool = False,
        experiment_name: str | None = None,
        runtime: Runtime | None = None,
        modules: list[str] | None = None,
        qpu: str | None = None,
        simulate: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Build a script from func, submit it, block until done, return the result.

        This is the single call most users need: it combines
        ``build_script`` + ``submit`` + ``wait`` into one blocking call
        that behaves like a normal (if slow) function call. interval
        defaults to self.default_interval when not given. Pass
        stream=True to print live log output while waiting.

        runtime : "apptainer", "ray" or "eessi" (optional) -- submits
            through /api/v2/jobs; see submit(). modules= goes with
            runtime="eessi". Without runtime=, container= works as before.

        container : "ephemeral" (default), "ray", or your own image
            ("cr.surf.nl/group/project/image:tag") -- see submit()'s
            docstring for the full explanation. With container="ray",
            func can call ray.init(address="auto") directly; the
            cluster is already up by the time it runs. resources.nodes
            then controls cluster size, and the rest of `resources`
            applies per node.

        artifacts : dict[str, str] | None
            Maps a parameter name on `func` to a local file path (a
            CSV, image, text file, whatever the job needs). Each file
            is uploaded automatically before submission; the matching
            parameter on `func` receives the downloaded file's local
            path once the job is running -- no special import or
            function call needed in the wrapped function, it's just an
            ordinary argument. You never handle an S3 key, bucket, or
            credential yourself -- upload and download are both fully
            automatic. `boto3` is added to `dependencies` automatically
            when artifacts are used. See build_script's docstring for
            the exact binding mechanism. Works identically regardless
            of container=.

        resources : optional overrides for cpus/memory/time/partition/gpu
            -- see submit().

        track, experiment_name : optional MLflow experiment tracking --
            see submit(). track=False (default) is a no-op.

        qpu, simulate : a hybrid quantum-HPC job -- see submit(). (They
            are this method's own arguments, so func cannot take
            arguments with those names.)

        Raises
        ------
        ValueError
            If tier or cluster is given with container="ray".
        ArtifactNotFoundError
            If a local path in `artifacts` doesn't exist.
        NotSelfContainedError
            If func closes over outer variables (from build_script).
        Ai4ScienceConnectionError, Ai4ScienceAPIError
            If artifact upload, submission, or polling fails.
        Ai4ScienceTimeoutError
            If the job doesn't finish within `timeout`.
        Ai4ScienceJobFailedError
            If the job finishes with a status other than 'completed'.
        """
        resolved_artifacts = self._upload_artifacts(artifacts) if artifacts else None

        deps = list(dependencies or [])
        # boto3 is only needed for a bare S3 key (older server); download
        # URLs are fetched with the standard library.
        needs_boto3 = resolved_artifacts and any(
            not is_download_url(ref) for ref in resolved_artifacts.values()
        )
        # (EESSI jobs take modules, not pip dependencies.)
        if needs_boto3 and "boto3" not in deps and runtime != "eessi":
            deps.append("boto3")

        script = build_script(func, args=args, kwargs=kwargs, artifacts=resolved_artifacts)
        job = self.submit(
            script,
            dependencies=deps,
            hf_token=hf_token,
            resources=resources,
            tier=tier,
            cluster=cluster,
            container=container,
            track=track,
            experiment_name=experiment_name,
            runtime=runtime,
            modules=modules,
            qpu=qpu,
            simulate=simulate,
        )
        result = job.wait(interval=interval, timeout=timeout, stream=stream, on_log=on_log)
        if result.status != "completed":
            raise Ai4ScienceJobFailedError(
                f"job {job.job_id} finished with status={result.status} "
                f"(exit_code={result.exit_code}). "
                f"Logs: {self._job_url(job.job_id, 'logs')}",
                job_id=job.job_id,
                status=result.status,
                exit_code=result.exit_code,
            )
        return result.result



    def qpus(self) -> list[dict[str, Any]]:
        """The QPUs jobs can use (qpu=), each with its "site": name,
        qubits, technology, interface, SDKs, simulator, active."""
        url = f"{self.base_url}/api/v1/resources/clusters"
        resp = self._get(url, action="Listing QPUs")
        _raise_for_response(resp, action="Listing QPUs")
        return [
            {**qpu, "site": cluster["name"]}
            for cluster in resp.json().get("clusters", [])
            for qpu in cluster.get("qpus", [])
        ]

    def tracking_run(self, job_id: str) -> dict[str, Any]:
        """GET /api/v1/mlflow/{job_id}/run: the MLflow run of a job that was
        submitted with track=True -- its status, params, metrics, tags and
        UI link.

        Raises
        ------
        Ai4ScienceAPIError
            With the server's explanation: 404 if the job has no run
            (not submitted with track=True, or MLflow was unreachable at
            submission), 503 if the tracking server is unreachable now.
        Ai4ScienceConnectionError
            If the API itself can't be reached.
        """
        if self.mlflow_token:
            raise Ai4ScienceError(
                "With an MLflow login, use the job handle from submit(): "
                "job.tracking_run()."
            )
        if _is_v2(job_id):  # MLflow runs are tagged with the Slurm job id
            job_id = str(self.job(job_id).slurm_job_id)
        resp = _request(
            "GET",
            f"{self.base_url}/api/v1/mlflow/{job_id}/run",
            action=f"Fetching the MLflow run for job {job_id}",
            headers=self._auth_headers(),
            timeout=30,
        )
        return resp.json()

    def runs(self, experiment_name: str, limit: int = 50) -> list[dict[str, Any]]:
        """GET /api/v1/mlflow/by-name/{user}/{experiment}/runs: your runs of
        one experiment (the experiment_name given at submission), newest
        first -- run_id, job_id, status, start_time, metrics, ui_url."""
        if self.mlflow_token:
            return self._native().runs(experiment_name, limit)
        resp = _request(
            "GET",
            f"{self.base_url}/api/v1/mlflow/by-name/{self.user}/{experiment_name}/runs",
            action=f"Listing runs of {experiment_name}",
            params={"limit": limit},
            headers=self._auth_headers(),
            timeout=30,
        )
        return resp.json()["items"]

    def list_models(self) -> list[dict[str, Any]]:
        """GET /api/v1/mlflow/models: the models your jobs registered, each
        with its versions (newest first). A job registers one under the
        name prefix in its HIPPOCAMPUS_MODEL_PREFIX environment variable."""
        if self.mlflow_token:
            # shortcut: the hosted MLflow's searches return none of your own
            # models; list them natively once its search finds them.
            raise Ai4ScienceError(
                "Listing models is not available with an MLflow login yet; "
                "download_model(name, version) works."
            )
        resp = _request(
            "GET",
            f"{self.base_url}/api/v1/mlflow/models",
            action="Listing models",
            params={"user": self.user},
            headers=self._auth_headers(),
            timeout=30,
        )
        return resp.json()["items"]

    def download_model(
        self, name: str, version: int | str = "latest", dest: str | Path = "."
    ) -> Path:
        """Download one of your models and unpack it into dest/<name>-v<n>/,
        an MLflow model directory: mlflow.pyfunc.load_model(<that dir>) runs
        it anywhere with the libraries in its requirements.txt."""
        if self.mlflow_token:
            return self._native().download_model(name, version, Path(dest))
        resp = _request(
            "GET",
            f"{self.base_url}/api/v1/mlflow/models/{name}/versions/{version}/download",
            action=f"Downloading model {name} version {version}",
            params={"user": self.user},
            headers=self._auth_headers(),
            timeout=600,
            stream=True,
        )
        target = Path(dest) / f"{name}-v{resp.headers['X-Model-Version']}"
        # Through a temporary file: a model can be larger than free memory.
        with tempfile.TemporaryFile() as archive_file:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                archive_file.write(chunk)
            with zipfile.ZipFile(archive_file) as archive:
                archive.extractall(target)
        return target

    def job(self, job_id: str) -> Ai4ScienceJob:
        """A handle to an existing job, e.g. one submitted earlier. For an
        /api/v2 job (UUID) its runtime, container and Slurm job id are
        looked up (GET /api/v2/jobs/{id})."""
        if not _is_v2(job_id):
            return Ai4ScienceJob(self, str(job_id))
        resp = _request(
            "GET",
            f"{self.base_url}/api/v2/jobs/{job_id}",
            action=f"Fetching job {job_id}",
            headers=self._auth_headers(),
            timeout=15,
        )
        job = JobV2.model_validate(resp.json())
        return Ai4ScienceJob(
            self,
            job.id,
            runtime=job.runtime,
            container=job.container,
            slurm_job_id=job.slurm_job_id,
        )
