"""QAOA for MaxCut as a hybrid quantum-HPC job.

The optimizer runs on a cluster node; every evaluation runs the QAOA
circuit through ai4s_quantum.sampler(): the QPU's simulator with
simulate=True (test there first), the QPU itself without it. The job
holds the QPU for its whole run, so the loop never queues per circuit.

    python examples/qaoa_hybrid.py            # simulator
    python examples/qaoa_hybrid.py --qpu      # the QPU (after a good run)

Needs AI4S_BASE_URL, AI4S_USER, AI4S_TOKEN (or a .env), and a QPU name
from Ai4ScienceClient.qpus() in AI4S_QPU.
"""

import os
import sys

from ai4science_client import job


def qaoa_maxcut(edges, layers=1, shots=2000, maxiter=60):
    """Runs remotely: everything it needs is imported inside."""
    import ai4s_quantum
    import numpy as np
    from qiskit import QuantumCircuit, transpile
    from scipy.optimize import minimize

    n = 1 + max(max(edge) for edge in edges)
    print("QPU:", ai4s_quantum.info(), flush=True)
    sampler = ai4s_quantum.sampler()
    target = ai4s_quantum.backend()

    def circuit(params):
        gammas, betas = params[:layers], params[layers:]
        qc = QuantumCircuit(n)
        qc.h(range(n))
        for gamma, beta in zip(gammas, betas):
            for i, j in edges:
                qc.rzz(2 * gamma, i, j)
            qc.rx(2 * beta, range(n))
        qc.measure_all()
        return transpile(qc, target) if target is not None else qc

    def cut(bits):  # bits[k] is qubit k (Qiskit prints qubit 0 last)
        return sum(bits[i] != bits[j] for i, j in edges)

    def expected_cut(counts):
        total = sum(counts.values())
        return sum(cut(key[::-1]) * c for key, c in counts.items()) / total

    evaluations = []

    def cost(params):
        counts = sampler.run([circuit(params)], shots=shots).result()[0].data.meas
        value = expected_cut(counts.get_counts())
        evaluations.append(value)
        print(f"evaluation {len(evaluations)}: expected cut {value:.3f}", flush=True)
        return -value

    start = np.full(2 * layers, 0.5)
    result = minimize(cost, start, method="COBYLA", options={"maxiter": maxiter})
    counts = sampler.run([circuit(result.x)], shots=shots).result()[0].data.meas
    best = max(counts.get_counts().items(), key=lambda kv: (cut(kv[0][::-1]), kv[1]))
    return {
        "mode": ai4s_quantum.mode(),
        "expected_cut": float(-result.fun),
        "best_partition": best[0][::-1],
        "best_cut": cut(best[0][::-1]),
        "evaluations": len(evaluations),
    }


if __name__ == "__main__":
    on_qpu = "--qpu" in sys.argv
    remote = job(
        base_url=os.environ["AI4S_BASE_URL"],
        user=os.environ["AI4S_USER"],
        token=os.environ["AI4S_TOKEN"],
        qpu=os.environ["AI4S_QPU"],
        simulate=not on_qpu,
        dependencies=["qiskit", "scipy", "numpy"],
        stream=True,
    )(qaoa_maxcut)
    ring = [(0, 1), (1, 2), (2, 3), (3, 0)]  # best cut: 4 (0101 or 1010)
    print(remote(ring))
