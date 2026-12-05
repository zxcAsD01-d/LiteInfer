"""Qwen4 QSA geometry, without downloading model weights."""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path


@dataclass(frozen=True)
class Geometry:
    kv_heads: int
    head_dim: int
    group_tokens: int
    selected_tokens: int
    dtype_bytes: int = 2
    query_heads: int = 0

    def __post_init__(self):
        if min(self.kv_heads, self.head_dim, self.group_tokens, self.selected_tokens) <= 0:
            raise ValueError("Geometry dimensions must be positive")
        if self.dtype_bytes != 2 or self.selected_tokens % self.group_tokens:
            raise ValueError("Require BF16 and a complete QSA group budget")
        if self.query_heads < 0 or (self.query_heads and self.query_heads % self.kv_heads):
            raise ValueError("Query heads must be a multiple of KV heads")

    @property
    def elements_per_group(self) -> int:
        return 2 * self.group_tokens * self.kv_heads * self.head_dim

    @property
    def bytes_per_group(self) -> int:
        return self.elements_per_group * self.dtype_bytes

    @property
    def selected_groups(self) -> int:
        return self.selected_tokens // self.group_tokens


def load_geometry(path: Path) -> tuple[Geometry, dict[str, object]]:
    raw = path.read_bytes()
    config = json.loads(raw)
    text = config.get("text_config", config)
    result = Geometry(text["num_key_value_heads"], text["head_dim"],
                      text["indexer_compress_ratio"], text["indexer_budget"],
                      query_heads=text["num_attention_heads"])
    if result.selected_tokens % result.group_tokens:
        raise ValueError("QSA budget must be divisible by compression group size")
    return result, {"geometry": asdict(result), "config_sha256": hashlib.sha256(raw).hexdigest(),
                    "scope": "one QSA layer, BF16 K/V; excludes GDN, indexer, weights and model execution"}
