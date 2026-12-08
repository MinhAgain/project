from pathlib import Path

DATA_DIR = Path("data/raw")
SEED = 42
METERS = [0, 1, 2, 3]   # cả nhóm đổi cùng lúc nếu chỉ làm điện: [0]
N_FOLDS = 4

PRIMARY_USES = [
    "Education", "Entertainment/public assembly", "Food sales and service",
    "Healthcare", "Lodging/residential", "Manufacturing/industrial", "Office",
    "Other", "Parking", "Public services", "Religious worship", "Retail",
    "Services", "Technology/science", "Utility", "Warehouse/storage",
]
