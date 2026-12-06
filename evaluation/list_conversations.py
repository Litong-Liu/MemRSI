#!/usr/bin/env python3
"""Print the test conversations of a benchmark split, one per line, after auditing the split."""

from __future__ import annotations

import argparse

import common

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    common.add_dataset_arguments(parser)
    for conversation in common.load_split(parser.parse_args()).conversations:
        print(conversation.data_name)
