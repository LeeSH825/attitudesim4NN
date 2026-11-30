"""Only public result summaries and bounded-duration peer failure observations are retained."""

AGENT_SCHEMA = """
CREATE TABLE result_summaries(
    network_id TEXT NOT NULL, generation INTEGER NOT NULL, job_id TEXT NOT NULL,
    saved_at REAL NOT NULL, summary TEXT NOT NULL, PRIMARY KEY(network_id,generation,job_id));
CREATE TABLE result_failures(
    network_id TEXT NOT NULL, generation INTEGER NOT NULL, asset_id TEXT NOT NULL, node_id TEXT NOT NULL,
    observed_at REAL NOT NULL, reason TEXT NOT NULL, PRIMARY KEY(network_id,generation,asset_id,node_id));
"""
