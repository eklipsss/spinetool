from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .spine_preprocessing import SpineRecord
from .statuses import (
    MERGE_STATUS_MISSING_MAPPING,
    MERGE_STATUS_NOT_APPLICABLE,
    MERGE_STATUS_SUCCESS,
)

EXCITATORY_CELL_TYPES = {
    "23P",
    "4P",
    "5P-IT",
    "5P-NP",
    "5P-PT",
    "6P-CT",
    "6P-IT",
    "6P-U",
    "WM-P",
    "Unsure E",
    # H01 (h01_celltype.csv): pyramidal and spiny non-pyramidal neurons
    "PYRAMIDAL",
    "SPINY_ATYPICAL",
}
INHIBITORY_CELL_TYPES = {"BC", "BPC", "MC", "NGC", "Unsure I", "INTERNEURON"}
# not neurons (H01 "OLIGO" = oligodendrocyte): no binary type; excluded from the spine and branch models by the callers
NON_NEURONAL_CELL_TYPES = {"OLIGO"}

# LabID: group folder -> (health, treatment, imaging series). branch ids: labid_unit_id
LABID_GROUPS = {
    "Wt": ("healthy", None, "wt"),
    "Wt_old": ("healthy", None, "wt_old"),
    "Wt+9009": ("healthy", "9009", "wt+9009"),
    "Ab": ("disease", None, "ab"),
    "Ab+9009": ("disease", "9009", "ab+9009"),
}
_LABID_NAME = re.compile(r"^(?:ab)?(\d+)(?:-(\d+))?", re.IGNORECASE)


def labid_unit_id(group: str, dendrite: str) -> str:
    """Id of a LabID branch = ``<group>_<folder name>`` (sanitised, ``_processed`` dropped). Every folder of a group is
    a SEPARATE branch (user decision 2026-10-24); it is the key of the processed tables (``neuron_id``). The grouping unit of the split and of
    the statistics is the source image since 2026-11-18 (``labid_source_id``: folders of one image are one cell). The numbers in the name are kept only as metadata
    (``labid_name_numbers``)."""
    name = str(dendrite).replace("_processed", "")
    return re.sub(r"[^A-Za-z0-9+]+", "_", f"{group}_{name}").strip("_")


_LABID_SOURCE = re.compile(r"^[A-Za-z]*?(\d+)(?=[^0-9]|$)")

# Source folders holding ONE stack for two image numbers (Wt: ``Исходники/4+5``, ``8+9``, one series each): crops of both numbers
# are cut from the same image, so they form one unit.
_LABID_SOURCE_MERGED = {("Wt", 4): "Wt_4+5", ("Wt", 5): "Wt_4+5", ("Wt", 8): "Wt_8+9", ("Wt", 9): "Wt_8+9"}


def labid_source_id(unit_id: str) -> str:
    """Id of the SOURCE IMAGE a LabID branch folder was cut from: ``<group>_<number>`` (``Ab_ab18_1`` and ``Ab_ab18_2`` -> ``Ab_18``).

    Several folders (dendrite fragments) of one source image come from one image of one cell, so they are NOT independent:
    the unit of the split and of the statistics is the source image (decision 2026-11-18; the folder stays the key of every
    processed table, ``labid_unit_id`` is unchanged). Verified for Ab (``Исходники/<N>`` holds the series of image N, see
    ``scripts/neuron_model/labid_acquisition_metadata.py``); for Wt, Ab+9009 and Wt+9009 the first number of the folder name
    is the image number too (checked 2026-11-18 against their source folders; Wt images 4+5 and 8+9 share one stack and are merged). An id without a group prefix or a number is
    returned unchanged (its own unit)."""
    group = labid_group(unit_id)
    if group is None:
        return str(unit_id)
    m = _LABID_SOURCE.match(str(unit_id)[len(group) + 1:])
    if not m:
        return str(unit_id)
    return _LABID_SOURCE_MERGED.get((group, int(m.group(1))), f"{group}_{int(m.group(1))}")


def labid_name_numbers(dendrite: str) -> Tuple[Optional[int], Optional[int]]:
    """The two numbers of a folder name like ``ab23-1_processed`` / ``1003-22`` (meaning unknown, metadata only)."""
    m = _LABID_NAME.match(str(dendrite).replace("_processed", ""))
    if not m:
        return None, None
    return int(m.group(1)), (int(m.group(2)) if m.group(2) else None)


def labid_group(neuron_id: str) -> Optional[str]:
    """Group of a LabID cell id (longest matching ``<group>_`` prefix)."""
    for group in sorted(LABID_GROUPS, key=len, reverse=True):
        if str(neuron_id).startswith(group + "_"):
            return group
    return None


PREFIX_RE = re.compile(r"^(?P<neuron>.+)_limb_(?P<limb>\d+)_branch_(?P<branch>\d+)$")


# the segmentation H01_Seg (used since 2026-11-01) first: on the NAS an older H01/merged_branches exists next to it
H01_MERGED_DIRS = ("H01/H01_Seg/merged_branches", "h01/H01_Seg/merged_branches", "h01/merged_branches", "H01/merged_branches")


def h01_merged_branches_dir(metadata_root: Path, require: Optional[str] = None) -> Path:
    """First ``merged_branches`` folder of H01 that exists (with ``require``: that CONTAINS this file)."""
    root = Path(metadata_root)
    for rel in H01_MERGED_DIRS:
        if (root / rel).exists() and (require is None or (root / rel / require).exists()):
            return root / rel
    return root / H01_MERGED_DIRS[0]


def h01_metadata_file(metadata_root: Path, name: str) -> Optional[Path]:
    """``h01_celltype.csv`` / ``h01_layer.csv``: in the folder above the first ``merged_branches`` candidate that has it
    (before 2026-11-03 only next to the first EXISTING merged_branches folder - on the NAS the older H01/merged_branches,
    so the tables of H01/H01_Seg were not found)."""
    root = Path(metadata_root)
    for rel in H01_MERGED_DIRS:
        path = (root / rel).parent / name
        if path.exists():
            return path
    return None


def load_metadata_tables(metadata_root: Path, compartment_table: Optional[Any] = None) -> Dict[str, Any]:
    """``compartment_table``: a limb compartment table to use INSTEAD of the default one of its dataset (column
    ``dataset``, default minnie65), e.g. the direction rule (scripts/neuron_model/apical_by_direction.py
    ``limb_compartments_direction.parquet``). Same format as minnie65_limb_compartments_length_rule.parquet. A list of
    tables (2026-12-08) replaces the table of each of their datasets (Minnie65 and H01 direction tables at once)."""
    metadata_root = Path(metadata_root)
    if not metadata_root.exists():
        # A relative default (SpinePreprocessingConfig.metadata_root =
        # Path("datasets")) resolves against the process's CWD, which in a
        # notebook is often the notebook's own directory, not the repo root -
        # this then silently resolves to a nonexistent path and every
        # species/cell_type/compartment lookup below quietly returns None
        # (visible only as merge_metadata_status="partial_missing_...").
        # Pass metadata_root explicitly (e.g. REPO_ROOT / "datasets") to avoid this.
        warnings.warn(
            f"metadata_root does not exist: {metadata_root} - species/cell_type/"
            "compartment will resolve to null for every spine. Pass an explicit, "
            "absolute metadata_root instead of relying on the CWD-relative default.",
            stacklevel=2,
        )
    minnie_root = metadata_root / "minnie65"
    h01_root = metadata_root / "h01"
    metadata: Dict[str, Any] = {
        "merge_mapping": {},
        "cell_types": {},
        "compartments": {},
    }

    mapping_paths = {
        "minnie65": minnie_root / "merged_branches" / "single_child_merge_mapping.parquet",
        "minnie": minnie_root / "merged_branches" / "single_child_merge_mapping.parquet",
        "h01": h01_merged_branches_dir(metadata_root, "h01_single_child_merge_mapping.parquet") / "h01_single_child_merge_mapping.parquet",
    }
    metadata["merge_lookup"] = {}
    for dataset, path in mapping_paths.items():
        if path.exists():
            mapping = normalize_merge_mapping(pd.read_parquet(path))
            metadata["merge_mapping"][dataset] = mapping
            metadata["merge_lookup"][dataset] = {
                (str(row.neuron_id), int(row.limb_id), int(row.original_branch_id)): int(row.merged_branch_id)
                for row in mapping.itertuples()
            }

    # H01: h01_celltype.csv / h01_layer.csv next to the merged_branches folder of the segmentation (neuron_id without the
    # "neuron_" prefix of the folders, which is added here so the keys match the S / branch tables)
    for name, key, column in (("h01_celltype.csv", "cell_types", "cell_type"), ("h01_layer.csv", "layers", "layer")):
        path = h01_metadata_file(metadata_root, name)
        if path is not None:
            table = pd.read_csv(path)
            metadata.setdefault(key, {})["h01"] = {
                f"neuron_{int(row.neuron_id)}": str(getattr(row, column))
                for row in table.itertuples()
                if pd.notna(row.neuron_id) and pd.notna(getattr(row, column))
            }

    cell_path = minnie_root / "cell_types_with_nucleus.csv"
    if cell_path.exists():
        cell = pd.read_csv(cell_path)
        metadata["cell_types"]["minnie65"] = {
            str(row.segment_id): str(row.cell_type)
            for row in cell.itertuples()
            if pd.notna(row.segment_id) and pd.notna(row.cell_type)
        }
        metadata["cell_types"]["minnie"] = metadata["cell_types"]["minnie65"]

    compartment_path = minnie_root / "minnie65_limb_compartments_length_rule.parquet"
    if compartment_path.exists():
        compartments = pd.read_parquet(compartment_path)
        metadata["compartments"]["minnie65"] = compartment_lookup(compartments)
        metadata["compartments"]["minnie"] = metadata["compartments"]["minnie65"]

    tables = [] if compartment_table is None else [compartment_table] if isinstance(compartment_table, (str, Path)) else list(compartment_table)
    for path in tables:
        table = pd.read_parquet(path)
        kind = str(table["dataset"].iloc[0]) if "dataset" in table.columns and len(table) else "minnie65"
        kind = "h01" if kind.lower().startswith("h01") else "minnie65" if kind.lower().startswith("minnie") else kind
        metadata["compartments"][kind] = compartment_lookup(table)
        if kind == "minnie65":
            metadata["compartments"]["minnie"] = metadata["compartments"]["minnie65"]
    if tables:
        metadata["compartment_table"] = str(tables[0]) if len(tables) == 1 else [str(t) for t in tables]

    return metadata


def normalize_merge_mapping(frame: pd.DataFrame) -> pd.DataFrame:
    parsed = frame["prefix"].astype(str).map(parse_branch_prefix)
    result = pd.DataFrame(parsed.tolist())
    result["merged_branch_id"] = frame["merged_branch_id"].astype(int)
    result["merged_member_count"] = frame["merged_member_count"].astype(int)
    result["was_merged"] = frame["was_merged"].astype(bool)
    if "merged_parent_branch_id" in frame.columns:
        result["merged_parent_branch_id"] = frame["merged_parent_branch_id"].astype(int)
    return result


def parse_branch_prefix(prefix: str) -> Dict[str, Any]:
    match = PREFIX_RE.match(prefix)
    if match is None:
        raise ValueError(f"Cannot parse branch prefix: {prefix}")
    return {
        "neuron_id": match.group("neuron"),
        "limb_id": int(match.group("limb")),
        "original_branch_id": int(match.group("branch")),
    }


_LIMB_SUFFIX = re.compile(r"_limb_(\d+)$")
NO_COMPARTMENT_LABELS = {"not_applicable", "nan", "None", ""}  # = no row (compartment unknown)


def compartment_lookup(frame: pd.DataFrame) -> Dict[Tuple[str, int], str]:
    """``{(neuron, limb): compartment}``. In ``minnie65_limb_compartments_length_rule.parquet`` the column ``limb_id`` is a
    RUNNING row index over the whole table (0..7 for the first neuron, 8..12 for the second, ...), the limb of the neuron
    is the suffix of ``limb`` (``<neuron>_limb_003``); ``limb_id`` is used only when ``limb`` is absent."""
    result: Dict[Tuple[str, int], str] = {}
    has_limb = "limb" in frame.columns
    for row in frame.itertuples():
        limb = None
        if has_limb and isinstance(row.limb, str):
            match = _LIMB_SUFFIX.search(row.limb)
            limb = int(match.group(1)) if match else None
        if limb is None:
            limb = int(row.limb_id)
        if isinstance(row.compartment, str) and row.compartment not in NO_COMPARTMENT_LABELS:
            result[(str(row.neuron), limb)] = str(row.compartment)
    return result


def identity_columns(record: SpineRecord, metadata: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "dataset": record.dataset,
        "neuron_id": record.neuron_id,
        "limb_id": id_to_int(record.limb_id),
        "original_branch_id": id_to_int(record.branch_id),
        "merged_branch_id": merged_branch_id(record, metadata),
        "spine_id": id_to_int(record.spine_id),
    }


def dataset_metadata(record: SpineRecord, metadata: Dict[str, Any]) -> Dict[str, Any]:
    kind = dataset_kind(record.dataset)
    ctype = cell_type(record, metadata)
    out = {
        "species": species(kind),
        "health": health(kind),
        "cell_type": ctype,
        "cell_type_binary": cell_type_binary(ctype),
        "compartment": compartment(record, metadata),
        "treatment": None,
        "imaging_series": None,
    }
    if kind == "labid":  # health / treatment / series come from the group encoded in the cell id
        group = labid_group(record.neuron_id)
        if group is not None:
            out["health"], out["treatment"], out["imaging_series"] = LABID_GROUPS[group]
    return out


def species(kind: str) -> str:
    if kind == "h01":
        return "human"
    if kind in {"minnie", "minnie65", "labid"}:
        return "mouse"
    return "unknown"


def health(kind: str) -> Optional[str]:
    if kind in {"h01", "minnie", "minnie65"}:
        return "healthy"
    if kind == "labid":
        return None
    return "unknown"


def cell_type(record: SpineRecord, metadata: Dict[str, Any]) -> Optional[str]:
    lookup = metadata.get("cell_types", {}).get(dataset_kind(record.dataset), {})
    return lookup.get(str(record.neuron_id))


def cell_type_binary(value: Optional[str]) -> Optional[str]:
    if value in EXCITATORY_CELL_TYPES:
        return "excitatory"
    if value in INHIBITORY_CELL_TYPES:
        return "inhibitory"
    return None


def compartment(record: SpineRecord, metadata: Dict[str, Any]) -> Optional[str]:
    lookup = metadata.get("compartments", {}).get(dataset_kind(record.dataset), {})
    return lookup.get((str(record.neuron_id), id_to_int(record.limb_id)))


def merged_branch_id(record: SpineRecord, metadata: Dict[str, Any]) -> Optional[int]:
    kind = dataset_kind(record.dataset)
    lookup = metadata.get("merge_lookup", {}).get(kind)
    if lookup is not None:
        key = (str(record.neuron_id), id_to_int(record.limb_id), id_to_int(record.branch_id))
        return lookup.get(key)
    mapping = metadata.get("merge_mapping", {}).get(kind)
    if mapping is None:
        return id_to_int(record.branch_id)
    local = mapping[
        (mapping.neuron_id.astype(str) == str(record.neuron_id))
        & (mapping.limb_id.astype(int) == id_to_int(record.limb_id))
        & (mapping.original_branch_id.astype(int) == id_to_int(record.branch_id))
    ]
    if len(local) == 0:
        return None
    return int(local.merged_branch_id.iloc[0])


def merge_metadata_status(record: SpineRecord, metadata: Dict[str, Any]) -> str:
    kind = dataset_kind(record.dataset)
    if kind == "labid":
        return MERGE_STATUS_NOT_APPLICABLE
    if merged_branch_id(record, metadata) is None:
        return MERGE_STATUS_MISSING_MAPPING
    missing = []
    if kind in {"minnie", "minnie65"}:
        if cell_type(record, metadata) is None:
            missing.append("cell_type")
        if compartment(record, metadata) is None:
            missing.append("compartment")
    if kind == "h01" and cell_type(record, metadata) is None:
        missing.append("cell_type")
    return MERGE_STATUS_SUCCESS if not missing else "partial_missing_" + "_".join(missing)


def dataset_kind(dataset: str) -> str:
    value = str(dataset).lower()
    if "h01" in value:
        return "h01"
    if "minnie" in value or "microns" in value:
        return "minnie65"
    if "lab" in value:
        return "labid"
    return value


def id_to_int(value: Any) -> Optional[int]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value)
    match = re.search(r"(\d+)$", text)
    if match is None:
        return None
    return int(match.group(1))

