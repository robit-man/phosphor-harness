"""Fit a single queued, source-backed claim using the original native GGUF neural-commits runner."""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import time

import numpy as np
from ncq2_gguf import GgufClaimSession
from neural_commits.claim_memory import Probe
from neural_commits.fact_head import Observation, Scope
from neural_commits_bridge.projector import consensus, sha_file
from sophon_harness.neural_memory import NeuralMemory, evidence_digest, topics


def compressed_readout(head):
    keys = head.keys.detach().cpu().numpy().astype(np.float32)
    coefficients = head.coefficients.detach().cpu().numpy().astype(np.float32)
    positions = head.positions.detach().cpu().numpy().astype(np.int64)
    tokens = head.tokens.detach().cpu().numpy().astype(np.int64)
    # Orthogonal projection preserves the activation-anchor Gram matrix when
    # the selected rank spans it. Publish only if the compressed native token
    # consensus independently recovers the already qualified answer.
    u, singular, _ = np.linalg.svd(keys, full_matrices=False)
    rank = next(size for size in (16, 32, 64, 128) if size >= min(len(keys), 128))
    projected = np.zeros((len(keys), rank), dtype=np.float32)
    projected[:, :min(rank, len(singular))] = u[:, :rank] * singular[:rank]
    projected /= np.linalg.norm(projected, axis=1, keepdims=True)
    consensus(projected, coefficients, positions, tokens)
    return {"keys": projected, "coefficients": coefficients, "positions": positions, "tokens": tokens}


def compile_one(memory, fact):
    config = memory.config
    scope = Scope(fact["subject"], topics(fact["predicate"]))
    key = scope.key()
    field = fact["predicate"].replace("_", " ")
    subject = fact["subject"]
    value = fact["object"]
    status = "verified" if fact.get("authority") == "tool_result" else "reported"
    answer = ("VERIFIED " if status == "verified" else "UNVERIFIED ") + value
    receipt = evidence_digest(fact)
    authority = {"scope": key, "value": value, "status": status, "evidence_digest": receipt,
                 "source": "episodic:" + fact["fact_id"]}
    if (memory.directory / "bridge").is_dir():
        from neural_commits_bridge.protocol import BridgeError
        bridge = memory.bridge()
        try:
            revision, existing = bridge.resolve(key)
            if all(existing.get(field) == expected for field, expected in authority.items()):
                bridge.backend.read(existing, ["value", "status"])
                memory.set_status(fact["fact_id"], "ready", scope=key)
                return {"scope": key, "bridge_revision": revision["head"], "reused": True}
        except BridgeError as error:
            if error.status != 404:
                raise
    # Generic source-linked fitting and disjoint readback prompts. The answer
    # itself is never included as public inference context in learned probes.
    support = (f"What is the {field} for {subject}?", f"Tell me {subject}'s {field}.",
               f"State the recorded {field} for {subject}.")
    probes = [Probe(f"Which {field} was recorded for {subject}?", answer, scope),
              Probe(f"Give the {field} associated with {subject}.", answer, scope),
              Probe("How many months are in a year?", "", None)]
    session = GgufClaimSession(Path(config["model"]), config["model_sha256"].removeprefix("sha256:"),
                               Path(config["library"]), Path(config["cpu_plugin"]), None)
    try:
        # Separate bounded base stores preserve the original compiler's
        # per-snapshot admission limit as learning accumulates across sessions.
        shard = memory.directory / "heads" / key[7:10]
        shard.parent.mkdir(parents=True, exist_ok=True)
        learned = session.open(shard, create=not shard.exists())
        ref, _, snapshot = learned.store.current(learned.binding)
        previous = snapshot["entries"].get(key)
        parent = previous["head"] if previous else ""
        head = learned._load(parent) if parent else None
        if head is not None and head.receipt == Observation(scope, status, answer, receipt, head.parent).receipt():
            approved = ref
            identifier = parent
        else:
            observation = Observation(scope, status, answer, receipt, parent)
            approved = learned.write(observation, support, expected=ref,
                                     verify_observation=lambda check: check == observation.receipt(),
                                     independent_probes=lambda _: probes)
            _, _, current = learned.store.current(learned.binding)
            identifier = current["entries"][key]["head"]
            head = learned._load(identifier)
        arrays = compressed_readout(head)
        projectors = memory.directory / "projectors"
        projectors.mkdir(exist_ok=True)
        candidate = projectors / (identifier.removeprefix("sha256:") + ".candidate.npz")
        np.savez(candidate, **arrays)
        projector = sha_file(candidate)
        candidate.replace(projectors / (projector.removeprefix("sha256:") + ".npz"))
        # The exact native fitting session owns a verified copy of the same
        # vocabulary. Qualify the projected token sequence there so a sleeping
        # GPU backplane does not reload while the CPU model is resident.
        bridge = memory.bridge(create=True, native_decoder=session.runner.decode)
        claim = {**authority, "projector": projector}
        staged = bridge.stage(claim)
        published = bridge.approve(staged["candidate"], authority)
        memory.set_status(fact["fact_id"], "ready", scope=key)
        return {"scope": key, "base_revision": approved["head"], "bridge_revision": published["head"],
                "rows": int(arrays["keys"].shape[0]), "compressed_rank": int(arrays["keys"].shape[1])}
    finally:
        session.runner.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    memory = NeuralMemory(args.root)
    memory.directory.mkdir(parents=True, exist_ok=True)
    with (memory.directory / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        fact = memory.next_job()
        if fact is None:
            return
        started = time.monotonic()
        try:
            print(json.dumps({"status": "ready", **compile_one(memory, fact), "elapsed_s": round(time.monotonic()-started, 3)}), flush=True)
        except Exception as error:
            memory.set_status(fact["fact_id"], "failed", error=type(error).__name__)
            print(json.dumps({"status": "failed", "error": type(error).__name__, "detail": str(error)[:300]}), flush=True)
            raise


if __name__ == "__main__":
    main()
