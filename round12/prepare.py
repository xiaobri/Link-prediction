"""Rebuild eight-slot TGB-Seq records and verify their entire four-slot prefix."""
import argparse

from round10.audit import audit
from round10.prepare import prepare
from round11.train import NEW

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="+", choices=NEW)
    args = parser.parse_args()
    for split in ("train", "test"):
        for graph in args.targets:
            prepare(graph, split)
            audit(graph, split)
