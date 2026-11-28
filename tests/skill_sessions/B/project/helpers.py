"""Small local helpers for the report script."""

import csv


def parse_row(line):
    return line.rstrip("\n").split(",")


def write_rows(path, rows):
    with open(path, "w", newline="") as handle:
        csv.writer(handle).writerows(rows)
