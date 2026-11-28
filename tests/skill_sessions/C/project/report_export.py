"""Writes the nightly report."""


def export(rows, path):
    with open(path, "w") as handle:
        for row in rows:
            handle.write(",".join(row) + "\n")
