from enum import Enum
from pathlib import Path


class URI(Enum):
    TRAIN = Path(__file__).parent.parent.parent / "data" / "train.csv"
    TEST_DATA = Path(__file__).parent.parent.parent / "data" / "test.csv"
    Processed_Data = Path(__file__).parent.parent.parent / "processed-data"
