import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path(os.getenv("DATA_DIR", "data"))
    top_k: int = int(os.getenv("TOP_K", "20"))
    rrf_k: int = int(os.getenv("RRF_K", "60"))
    domain: str = "fiqa"


settings = Settings()
