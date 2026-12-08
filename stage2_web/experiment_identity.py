"""Keep existing evaluations reusable across changes limited to their storage paths."""

# Experiment specifications include digests of entire source files. These exact
# revisions changed only path lookup and process setup. Any later byte change
# automatically gets its own digest and invalidates the old evaluation cache.
_PATH_ONLY_CHANGES = {}


def evaluation_digest(path, digest):
    change = _PATH_ONLY_CHANGES.get(path.name)
    if change and digest == change[0]:
        return change[1]
    return digest
