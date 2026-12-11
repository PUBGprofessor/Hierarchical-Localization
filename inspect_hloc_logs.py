"""Inspect a trusted HLoc *_logs.pkl file without running localization again."""

import argparse
import csv
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np


SUMMARY_FIELDS = (
    "query",
    "pnp_status",
    "num_refs",
    "num_matches",
    "num_2d3d",
    "num_inliers",
    "inlier_ratio",
    "failure_reason",
)


def selected_cluster(record):
    if not isinstance(record, dict):
        return {}
    if "log_clusters" not in record:
        return record
    best_cluster = record.get("best_cluster")
    if best_cluster is None:
        return {"PnP_ret": None, "failure_reason": "no_successful_cluster"}
    return record["log_clusters"][best_cluster]


def summarize(query, record):
    pose = record.get("PnP_ret")
    status = "unknown"
    if "PnP_ret" in record:
        status = "success" if pose is not None else "failed"
    refs = record.get("db")
    keypoints = record.get("keypoints_query")
    num_2d3d = len(keypoints) if keypoints is not None else None
    num_inliers = pose.get("num_inliers") if pose is not None else None
    inlier_ratio = None
    if num_2d3d and num_inliers is not None:
        inlier_ratio = num_inliers / num_2d3d
    return {
        "query": query,
        "pnp_status": status,
        "num_refs": len(refs) if refs is not None else None,
        "num_matches": record.get("num_matches"),
        "num_2d3d": num_2d3d,
        "num_inliers": num_inliers,
        "inlier_ratio": inlier_ratio,
        "failure_reason": record.get("failure_reason"),
    }


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "todict"):
        return value.todict()
    if type(value).__module__.startswith("pycolmap") and hasattr(value, "name"):
        return value.name
    if isinstance(value, set) and value == {Ellipsis}:
        return ["..."]
    raise TypeError(f"Cannot export {type(value).__name__} to JSON")


def print_query(summary, record):
    detail = dict(summary, db=record.get("db"))
    pose = record.get("PnP_ret")
    if pose is not None:
        detail["PnP_ret"] = {
            key: value for key, value in pose.items() if key != "inlier_mask"
        }
    print(json.dumps(detail, default=json_value, ensure_ascii=False, indent=2))


def print_overview(inputs, summaries):
    for name, path in inputs.items():
        print(f"{name}: {path}")
    statuses = Counter(row["pnp_status"] for row in summaries)
    print(f"Queries in log: {len(summaries)}")
    print(
        f"PnP: {statuses['success']} success, {statuses['failed']} failed, "
        f"{statuses['unknown']} unknown"
    )
    for row in summaries[:5]:
        ratio = row["inlier_ratio"]
        ratio_text = f" ({ratio:.1%})" if ratio is not None else ""
        print(
            f"  {row['query']}: {row['pnp_status']}, "
            f"{row['num_inliers']}/{row['num_2d3d']} inliers{ratio_text}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, help="HLoc *_logs.pkl file")
    parser.add_argument("--query", help="Exact query name in the log, e.g. db/1003.jpg")
    parser.add_argument("--csv", type=Path, help="Export one summary row per selected query")
    parser.add_argument(
        "--json", type=Path, help="Export full selected records including correspondence arrays"
    )
    args = parser.parse_args()

    paths = [path.resolve() for path in (args.logs, args.csv, args.json) if path is not None]
    if len(paths) != len(set(paths)):
        parser.error("Use a different file path for the input and each export.")

    try:
        with args.logs.open("rb") as file:
            logs = pickle.load(file)
    except (ImportError, AttributeError) as error:
        parser.exit(
            1, f"Cannot load {args.logs}: {error}. Use the environment that ran HLoc.\n"
        )
    except (OSError, pickle.UnpicklingError, EOFError) as error:
        parser.exit(1, f"Cannot read {args.logs}: {error}\n")

    if not isinstance(logs, dict) or not isinstance(logs.get("loc"), dict):
        parser.error("Expected an HLoc log with a 'loc' dictionary.")

    records = logs["loc"]
    if args.query is not None:
        query = args.query if args.query in records else args.query.replace("\\", "/")
        if query not in records:
            parser.error(f"Query is absent from the log: {query}")
        records = {query: records[query]}

    inputs = {key: value for key, value in logs.items() if key != "loc"}
    selected = {query: selected_cluster(record) for query, record in records.items()}
    summaries = [summarize(query, record) for query, record in selected.items()]
    if args.query is None:
        print_overview(inputs, summaries)
    else:
        print_query(summaries[0], selected[query])

    try:
        if args.csv is not None:
            with args.csv.open("w", encoding="utf-8-sig", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS)
                writer.writeheader()
                writer.writerows(summaries)
            print(f"Wrote {args.csv}")
        if args.json is not None:
            with args.json.open("w", encoding="utf-8") as file:
                json.dump(
                    dict(inputs, summary=summaries, loc=records),
                    file,
                    default=json_value,
                    ensure_ascii=False,
                    indent=2,
                )
                file.write("\n")
            print(f"Wrote {args.json}")
    except (OSError, TypeError) as error:
        parser.exit(1, f"Cannot write export: {error}\n")


if __name__ == "__main__":
    main()
