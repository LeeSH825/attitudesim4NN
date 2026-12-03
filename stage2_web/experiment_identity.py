"""Keep existing evaluations reusable across changes limited to their storage paths."""

# Experiment specifications include digests of entire source files. These exact
# revisions changed only path lookup and process setup. Any later byte change
# automatically gets its own digest and invalidates the old evaluation cache.
_PATH_ONLY_CHANGES = {
    "experiments.py": (
        "f939318cfa137eb77015666056c1cd5174c77aae0b899c41c8e9078a2ab9da64",
        "58ac7db5887a3ccd6e4d1e7e42ba275eeb307986f67f3c73999891bd61398c1a",
    ),
    "stage9_checkpoints.py": (
        "87d90ede73eb1cc393d132f0203d4019c36be41872f4e2490adcd9040ddf0f35",
        "e05f7062272d132e0773b459a5a2b3e93d8a5cf21f733073d5a634290c80824a",
    ),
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
