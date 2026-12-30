"""qpu= / simulate=: hybrid quantum-HPC jobs go through /api/v2/jobs with
a `quantum` field; qpus() lists the QPUs the server knows."""

import pytest

from ai4science_client import Ai4ScienceClient, job
from tests.test_runtime_jobs import FakeServer, _response


@pytest.fixture
def server(monkeypatch):
    return FakeServer(monkeypatch)


def _client() -> Ai4ScienceClient:
    return Ai4ScienceClient(
        base_url="https://srv", user="alice", token="tok", interval=0
    )


def _sent(server) -> dict:
    ((_, _, kwargs),) = [c for c in server.calls if c[0] == "POST"]
    return kwargs["json"]


def test_a_qpu_job_is_an_apptainer_v2_job_with_quantum(server):
    _client().submit("print(1)", qpu="euro-ssq")
    body = _sent(server)
    assert body["runtime"] == "apptainer"
    assert body["quantum"] == {"qpu": "euro-ssq", "simulate": False}


def test_simulate(server):
    _client().submit("print(1)", qpu="euro-ssq", simulate=True)
    assert _sent(server)["quantum"] == {"qpu": "euro-ssq", "simulate": True}


def test_classical_jobs_send_no_quantum(server):
    _client().submit("print(1)", runtime="apptainer")
    assert "quantum" not in _sent(server)


@pytest.mark.parametrize(
    "kwargs",
    [{"simulate": True}, {"qpu": "euro-ssq", "runtime": "ray"}],
)
def test_bad_combinations_fail_before_sending(server, kwargs):
    with pytest.raises(ValueError):
        _client().submit("print(1)", **kwargs)
    assert server.calls == []


def test_the_decorator_forwards_qpu(server, monkeypatch):
    seen = {}

    def run(self, func, *args, **kwargs):
        seen.update(kwargs)
        return "ok"

    monkeypatch.setattr(Ai4ScienceClient, "run", run)

    @job(
        base_url="https://srv", user="alice", token="tok", qpu="euro-ssq", simulate=True
    )
    def qaoa():
        return 1

    assert qaoa() == "ok"
    assert (seen["qpu"], seen["simulate"]) == ("euro-ssq", True)


def test_qpus_lists_them_with_their_site(server, monkeypatch):
    clusters = {
        "clusters": [
            {"name": "snellius", "qpus": [{"name": "euro-ssq", "qubits": 16}]},
            {"name": "dev-slurm", "qpus": []},
        ]
    }
    original = server.request

    def request(method, url, **kwargs):
        if url.endswith("/api/v1/resources/clusters"):
            server.calls.append((method, url, kwargs))
            return _response(200, clusters)
        return original(method, url, **kwargs)

    monkeypatch.setattr(server, "request", request)
    import ai4science_client.client as client_module

    monkeypatch.setattr(
        client_module.requests, "get", lambda url, **kw: request("GET", url, **kw)
    )
    assert _client().qpus() == [{"name": "euro-ssq", "qubits": 16, "site": "snellius"}]
