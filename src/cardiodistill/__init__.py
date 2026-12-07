"""CardioDistill: Cross-lead knowledge distillation for single-lead ECG screening."""

__version__ = "0.1.0"

SUPERCLASSES: tuple[str, ...] = ("NORM", "MI", "STTC", "CD", "HYP")
SUPERCLASS_CN: dict[str, str] = {
    "NORM": "正常心电图 (NORM)",
    "MI": "心肌梗死 (MI)",
    "STTC": "ST/T 改变 (STTC)",
    "CD": "传导障碍 (CD)",
    "HYP": "心室肥厚 (HYP)",
}
LEAD_NAMES: tuple[str, ...] = (
    "I",
    "II",
    "III",
    "AVR",
    "AVL",
    "AVF",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
)
