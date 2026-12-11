"""按目标 map/query 清单重组已有的 HLoc 特征 H5 文件。"""

import argparse
import os
import tempfile
from pathlib import Path

import h5py


LOCAL_FEATURE_FILE = "feats-superpoint-n2048-rmax1024.h5"
GLOBAL_FEATURE_FILE = "global-feats-megaloc.h5"
LOCAL_DATASETS = {"keypoints", "descriptors", "scores", "image_size"}
GLOBAL_DATASETS = {"global_descriptor", "image_size"}


def feature_group_names(path, required_datasets, feature_label):
    """列出 H5 中有效的图像组，并验证每组都含有下游所需数据集。"""
    path = Path(path)
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(f"Missing {feature_label} feature file: {path}")

    groups = set()
    try:
        with h5py.File(path, "r") as features:
            def visit(name, obj):
                if not isinstance(obj, h5py.Group) or not name:
                    return
                keys = set(obj.keys())
                if not keys.intersection(required_datasets):
                    return
                missing = set(required_datasets) - keys
                if missing:
                    raise ValueError(
                        f"Invalid {feature_label} feature group {name!r} in {path}; "
                        f"missing datasets: {sorted(missing)}"
                    )
                invalid = [
                    dataset for dataset in required_datasets
                    if not isinstance(obj[dataset], h5py.Dataset)
                ]
                if invalid:
                    raise ValueError(
                        f"Invalid {feature_label} feature group {name!r} in {path}; "
                        f"expected datasets, found groups: {sorted(invalid)}"
                    )
                groups.add(name)

            features.visititems(visit)
    except OSError as exc:
        raise ValueError(f"Cannot read {feature_label} feature file {path}: {exc}") from exc
    return groups


def index_feature_sources(source_paths, required_datasets, feature_label):
    """按完整 HLoc 图像名索引源 H5；重复图名视为歧义并拒绝继续。"""
    image_sources = {}
    duplicates = set()
    for source_path in map(Path, source_paths):
        for name in feature_group_names(source_path, required_datasets, feature_label):
            if name in image_sources:
                duplicates.add(name)
            else:
                image_sources[name] = (source_path, name)
    if duplicates:
        raise ValueError(
            f"Ambiguous {feature_label} source image names across H5 files: "
            f"{sorted(duplicates)[:10]}"
        )
    return image_sources


def write_feature_subset(image_sources, image_names, output, required_datasets, feature_label):
    """将指定图像组物理复制到独立 H5，避免只建立指向源文件的链接。"""
    image_names = set(image_names)
    missing = image_names - image_sources.keys()
    if missing:
        raise ValueError(
            f"Missing {feature_label} features for {len(missing)} requested images: "
            f"{sorted(missing)[:10]}"
        )

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    source_paths = {source.resolve() for source, _ in image_sources.values()}
    if output.resolve() in source_paths:
        raise ValueError(f"Refusing to overwrite a source feature file: {output}")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{output.stem}.", suffix=".tmp.h5", dir=output.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)

        names_by_source = {}
        for name in sorted(image_names):
            source, group_name = image_sources[name]
            names_by_source.setdefault(source, []).append((name, group_name))

        with h5py.File(temporary, "w") as destination:
            for source_path, groups in names_by_source.items():
                with h5py.File(source_path, "r") as source:
                    for name, group_name in groups:
                        parts = name.split("/")
                        if not name or any(part in ("", ".", "..") for part in parts):
                            raise ValueError(f"Invalid H5 image name: {name!r}")
                        parent = destination
                        for part in parts[:-1]:
                            parent = parent.require_group(part)
                        source.copy(source[group_name], parent, name=parts[-1])

        actual_names = feature_group_names(temporary, required_datasets, feature_label)
        if actual_names != image_names:
            raise ValueError(
                f"Invalid {feature_label} split written to {output}: "
                f"missing={sorted(image_names - actual_names)[:10]}, "
                f"extra={sorted(actual_names - image_names)[:10]}"
            )
        os.replace(temporary, output)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return output


def split_local_features(source_paths, map_names, query_names, map_output, query_output,
                         required_datasets, feature_label):
    """合并源 database/query H5 后，按目标数据集成员关系重新分流。"""
    image_sources = index_feature_sources(
        source_paths, required_datasets, feature_label
    )
    map_names, query_names = set(map_names), set(query_names)
    overlap = map_names & query_names
    if overlap:
        raise ValueError(
            f"Target map and query {feature_label} names overlap: {sorted(overlap)[:10]}"
        )
    map_features = write_feature_subset(
        image_sources, map_names, map_output, required_datasets, feature_label
    )
    query_features = write_feature_subset(
        image_sources, query_names, query_output, required_datasets, feature_label
    )
    return map_features, query_features


def _read_name_list(path):
    names = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate image names in target list: {path}")
    if not names:
        raise ValueError(f"Target image list is empty: {path}")
    return names


def repartition_features(source_root, map_names, query_names, map_output, query_output):
    """将 MegaLoc 与 SuperPoint 特征按给定的 map/query 名称物理分流。"""
    source_root, map_output, query_output = (
        Path(source_root), Path(map_output), Path(query_output)
    )
    source_db = source_root / "database" / "hloc_outputs"
    source_query = source_root / "query" / "hloc_outputs"

    outputs = {}
    for filename, datasets, label in (
        (LOCAL_FEATURE_FILE, LOCAL_DATASETS, "SuperPoint"),
        (GLOBAL_FEATURE_FILE, GLOBAL_DATASETS, "MegaLoc"),
    ):
        outputs[label] = split_local_features(
            [source_db / filename, source_query / filename],
            map_names,
            query_names,
            map_output / filename,
            query_output / filename,
            datasets,
            label,
        )
    map_local, query_local = outputs["SuperPoint"]
    map_global, query_global = outputs["MegaLoc"]
    return map_local, map_global, query_local, query_global


def repartition_aachen_h5(source_root, target_root):
    """读取 seed13_60pct 清单并生成 map/query 的特征 H5。"""
    target_root = Path(target_root)
    map_names = _read_name_list(target_root / "database_list.txt")
    query_names = _read_name_list(target_root / "query_list.txt")
    return repartition_features(
        source_root,
        map_names,
        query_names,
        target_root / "database" / "hloc_outputs",
        target_root / "query" / "hloc_outputs",
    )


def _default_dataset_root():
    repo_root = Path(__file__).resolve().parents[3]
    candidates = (
        repo_root / "Aachen-Day-Night",
        repo_root.parent.parent / "Datasets" / "Aachen-Day-Night",
    )
    return next((path for path in candidates if path.is_dir()), candidates[-1])


def main(argv=None):
    dataset_root = _default_dataset_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=dataset_root / "colmap_out")
    parser.add_argument("--target-dir", type=Path, default=dataset_root / "seed13_60pct")
    args = parser.parse_args(argv)
    map_local, map_global, query_local, query_global = repartition_aachen_h5(
        args.source_dir, args.target_dir
    )
    print(f"SuperPoint map: {map_local}")
    print(f"MegaLoc map: {map_global}")
    print(f"SuperPoint query: {query_local}")
    print(f"MegaLoc query: {query_global}")


if __name__ == "__main__":
    main()
