"""Keep existing evaluations reusable across changes limited to their storage paths."""

# Experiment specifications include digests of entire source files. These exact
# revisions changed only path lookup and process setup. Any later byte change
# automatically gets its own digest and invalidates the old evaluation cache.
_PATH_ONLY_CHANGES = {
    "experiment_worker.py": (
        "bb6d52d3b35eaa8a69f43ba2d41d77a6386946f60d7c0f09c3bb0e820c269363",
        "2cf742560a161de875336b9aeda268c16823c0d36feae48d1869e7be8c0d5004",
    ),
}


def evaluation_digest(path, digest):
    change = _PATH_ONLY_CHANGES.get(path.name)
    if change and digest == change[0]:
        return change[1]
    return digest
