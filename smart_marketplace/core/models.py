"""
Core domain models for the Smart Marketplace Search and Real-Time Analytics System.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Any, Literal
import time
import hashlib
import json

@dataclass
class Product:
    id: str
    title: str
    description: str
    category_path: str  # e.g., "Electronics/Computers/Laptops"
    price: float        # in INR
    stock: int
    version: int = 1
    embedding: Optional[List[float]] = None
    fingerprint: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def compute_fingerprint(self, width_bits: int = 64) -> str:
        """
        Compute deterministic hash fingerprint of normalized text content.
        Used for fast collision pre-checks.
        """
        norm_text = f"{self.title.strip().lower()}::{self.description.strip().lower()}"
        h = hashlib.sha256(norm_text.encode('utf-8')).hexdigest()
        if width_bits == 64:
            val = int(h[:16], 16)
            self.fingerprint = f"{val:016x}"
        elif width_bits == 32:
            val = int(h[:8], 16)
            self.fingerprint = f"{val:08x}"
        elif width_bits == 8:
            val = int(h[:2], 16)
            self.fingerprint = f"{val:02x}"
        elif width_bits == 4:
            val = int(h[:1], 16)
            self.fingerprint = f"{val:01x}"
        else:
            self.fingerprint = h
        return self.fingerprint

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Product:
        return cls(**data)


@dataclass
class Event:
    event_id: str
    event_type: Literal["search", "view", "purchase"]
    user_id: str
    product_id: Optional[str] = None
    query: Optional[str] = None
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Event:
        return cls(**data)


@dataclass
class SearchQuery:
    query_text: str
    max_price: Optional[float] = None
    min_price: Optional[float] = None
    category_path: Optional[str] = None
    in_stock_only: bool = True
    k: int = 10
    method: Literal["hybrid", "bm25", "vector", "exact_scan"] = "hybrid"


@dataclass
class SearchResult:
    product: Product
    score: float
    lexical_score: float = 0.0
    vector_score: float = 0.0
    rank: int = 0
    match_reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "product": self.product.to_dict(),
            "score": round(self.score, 4),
            "lexical_score": round(self.lexical_score, 4),
            "vector_score": round(self.vector_score, 4),
            "rank": self.rank,
            "match_reasons": self.match_reasons
        }


@dataclass
class VersionSnapshot:
    version: int
    timestamp: float
    product_count: int
    total_inventory_units: int
    total_inventory_value: float
    catalogue_hash: str
    modified_product_id: Optional[str] = None
    change_description: str = ""

