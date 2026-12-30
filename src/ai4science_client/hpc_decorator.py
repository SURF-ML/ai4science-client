"""The @job decorator: sugar over Ai4ScienceClient.run.

If you don't want a decorator, you don't need this file at all --
Ai4ScienceClient.run(func, *args) or even a plain requests.post using
build_script() works just as well. This exists purely for callers who
prefer decorator ergonomics (e.g. matching an existing HPCFunc-style
codebase).
"""

from __future__ import annotations

import functools
from typing import Callable

from .client import Ai4ScienceClient, Runtime
from .schemas import SlurmResourceConfig


def job(
    base_url: str,
    user: str,
    token: str,
    dependencies: list[str] | None = None,
    artifacts: dict[str, str] | None = None,
    hf_token: str | None = None,
    interval: int = 10,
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
):
    """Decorator that runs the wrapped function on Snellius via ai4science.

    The wrapped function must be self-contained (no closures over outer
    variables; imports inside the function body) and its arguments/return
    value must be JSON-serializable.

    runtime : "apptainer", "ray" or "eessi" (optional)
        Submits through /api/v2/jobs (see Ai4ScienceClient.submit).
        modules= goes with runtime="eessi". Without runtime=, container=
        works as before.

    container : "ephemeral" (default), "ray", or your own image
        An image reference such as "cr.surf.nl/group/project/image:tag"
        runs the function in that image (bring your own container; see
        Ai4ScienceClient.submit). Otherwise:
        "ephemeral" runs the function as a single process. "ray" runs
        it against a live, multi-node Ray cluster the server
        bootstraps first -- the function can call
        ray.init(address="auto") directly. With container="ray",
        resources.nodes controls cluster size (head + nodes-1
        workers); the rest of `resources` describes what's requested
        on EACH node. See Ai4ScienceClient.submit for the full
        explanation.

    artifacts : dict[str, str] | None
        Maps a parameter name on the wrapped function to a local file
        path. Uploaded automatically before each call; the matching
        parameter receives the downloaded file's local path once
        running remotely -- no special import or function call needed.
        See Ai4ScienceClient.run / build_script for the full
        explanation -- this decorator just forwards the parameter.
        Works identically regardless of container=.

    qpu, simulate : a hybrid quantum-HPC job -- the wrapped function
        runs with a QPU held for its whole run (or, simulate=True, on that
        QPU's simulator). Inside it, `import ai4s_quantum` and use
        ai4s_quantum.sampler(). See Ai4ScienceClient.submit.

    Set stream=True to print live log output while the call blocks
    (client-side tailing -- see Ai4ScienceClient.wait).

    resources : optional overrides for cpus/memory/time/partition/gpu --
        see Ai4ScienceClient.submit. Unset fields use the server's
        defaults for that job type.

    tier, cluster : optional auto-tier-routing controls, ephemeral
        only -- ValueError at call time if combined with
        container="ray". tier="auto" (or a real tier id) estimates
        resource needs from dependencies/the wrapped function's source
        and routes to the smallest-fitting cluster; cluster pins a
        specific one directly. Both default to None -- omitting them
        runs on the server's single configured SLURM cluster,
        unchanged from before this existed. See Ai4ScienceClient.run
        for the full explanation -- this decorator just forwards the
        parameters.

    track, experiment_name : optional MLflow experiment tracking.
        track=False (default) is a no-op. Set track=True to have the
        server start an MLflow run for each call, tagged by that
        call's job_id; experiment_name picks which MLflow experiment
        it lands in. See Ai4ScienceClient.submit for the full
        explanation -- this decorator just forwards the parameters.

    Note on errors: base_url/user/token are validated immediately, when
    the decorator is applied (fail fast) -- a bad value raises ValueError
    at import/decoration time, not when the wrapped function is called.
    Once the wrapped function *is* called, any failure (unreachable API,
    rejected submission, timeout, job failure, missing artifact file)
    raises the corresponding exception from ai4science_client.exceptions
    -- see Ai4ScienceClient.run for the full list. This decorator doesn't
    catch or rewrap any of them.

    Example
    -------
    >>> @job(base_url="https://ai4science.dev.sdp.surf.nl",
    ...      user="juliusa", token=slurm_token,
    ...      resources=SlurmResourceConfig(cpus_per_task=32, memory_mb=64000))
    ... def custom_sum(x, y):
    ...     return x + y
    >>> custom_sum(3, 4)   # blocks, runs remotely, returns 7
    7

    >>> @job(base_url="https://ai4science.dev.sdp.surf.nl",
    ...      user="juliusa", token=slurm_token, container="ray",
    ...      resources=SlurmResourceConfig(nodes=4, cpus_per_task=16))
    ... def train_distributed():
    ...     import ray
    ...     ray.init(address="auto")
    ...     return {"nodes": len(ray.nodes())}
    >>> train_distributed()   # blocks, runs on a 4-node Ray cluster
    {'nodes': 4}

    >>> @job(base_url="https://ai4science.dev.sdp.surf.nl",
    ...      user="juliusa", token=slurm_token,
    ...      track=True, experiment_name="my-project")
    ... def train_step(lr):
    ...     return {"loss": 0.1}
    >>> train_step(0.01)   # blocks, runs remotely, tracked in MLflow
    {'loss': 0.1}
    """
    client = Ai4ScienceClient(base_url=base_url, user=user, token=token)

    def decorator(func: Callable):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            return client.run(
                func,
                *args,
                dependencies=dependencies,
                artifacts=artifacts,
                hf_token=hf_token,
                interval=interval,
                timeout=timeout,
                stream=stream,
                on_log=on_log,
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
                **kwargs,
            )

        wrapper.client = client  # escape hatch: .logs()/.results() access if needed
        return wrapper

    return decorator
