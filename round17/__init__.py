"""Train-only calibration with the frozen round 16 architecture and test panels."""

from round16.protocol import OUT as PREVIOUS

OUT = PREVIOUS.parent / "round17"
METHODS = ("ppr", "sum8", "fixed", "flow_counts")
