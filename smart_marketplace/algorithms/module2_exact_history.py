"""
Module 2: Exact Range, Category Path, and Versioned History Services (Sessions 7-12 / Milestone M2).

Topics Covered:
- L7/T7 & L8/T8: Category-Path Trie and Hierarchical Navigation.
- L9/T9 & L10/T10: Exact Range Query Engine (B-Tree / Segment Tree for Price & Stock Ranges).
- L11/T11 & L12/T12: Persistent Data Structures & Copy-on-Write Multi-Version Catalogue.
"""
from __future__ import annotations
import bisect
import time
from typing import List, Dict, Any, Tuple, Optional, Set
from smart_marketplace.core.models import Product, VersionSnapshot


# =====================================================================
# L7/T7 & L8/T8: Category-Path Trie Index
# =====================================================================

class CategoryTrieNode:
    def __init__(self, segment: str):
        self.segment: str = segment
        self.children: Dict[str, CategoryTrieNode] = {}
        self.product_ids: Set[str] = set()

    def get_all_descendant_product_ids(self) -> Set[str]:
        result = set(self.product_ids)
        for child in self.children.values():
            result.update(child.get_all_descendant_product_ids())
        return result


class CategoryPathTrie:
    """
    Trie index for hierarchical category paths (e.g. "Electronics/Computers/Laptops").
    Enables O(D) prefix navigation where D is path depth, plus fast subtree retrieval.
    """
    def __init__(self):
        self.root = CategoryTrieNode("")
        self.total_paths: int = 0

    def insert(self, category_path: str, product_id: str):
        segments = [s.strip() for s in category_path.strip("/").split("/") if s.strip()]
        curr = self.root
        for seg in segments:
            if seg not in curr.children:
                curr.children[seg] = CategoryTrieNode(seg)
            curr = curr.children[seg]
        curr.product_ids.add(product_id)
        self.total_paths += 1

    def remove(self, category_path: str, product_id: str):
        segments = [s.strip() for s in category_path.strip("/").split("/") if s.strip()]
        curr = self.root
        for seg in segments:
            if seg not in curr.children:
                return
            curr = curr.children[seg]
        curr.product_ids.discard(product_id)

    def query_subtree(self, prefix_path: str) -> Set[str]:
        """
        Return all product IDs belonging to this category or any subcategory.
        """
        if not prefix_path or prefix_path == "/":
            return self.root.get_all_descendant_product_ids()

        segments = [s.strip() for s in prefix_path.strip("/").split("/") if s.strip()]
        curr = self.root
        for seg in segments:
            if seg not in curr.children:
                return set()
            curr = curr.children[seg]
        return curr.get_all_descendant_product_ids()

    def get_category_tree_hierarchy(self, node: Optional[CategoryTrieNode] = None) -> Dict[str, Any]:
        if node is None:
            node = self.root
        return {
            "name": node.segment or "Root",
            "direct_count": len(node.product_ids),
            "subcategories": {
                child_seg: self.get_category_tree_hierarchy(child_node)
                for child_seg, child_node in node.children.items()
            }
        }


# =====================================================================
# L9/T9 & L10/T10: Exact Range Query Engine (Price & Stock)
# =====================================================================

class RangeIndex:
    """
    Indexed structure for 1D range queries on price and stock.
    Maintains sorted price entries with binary search (O(log N + K)),
    supporting combined price and stock filter evaluation.
    """
    def __init__(self, products: Optional[List[Product]] = None):
        # List of tuples: (price, stock, product_id)
        self.price_entries: List[Tuple[float, int, str]] = []
        self.product_lookup: Dict[str, Product] = {}
        if products:
            for p in products:
                self.insert(p)

    def insert(self, product: Product):
        self.product_lookup[product.id] = product
        entry = (product.price, product.stock, product.id)
        bisect.insort(self.price_entries, entry)

    def update(self, product: Product):
        self.delete(product.id)
        self.insert(product)

    def delete(self, product_id: str):
        if product_id in self.product_lookup:
            old_p = self.product_lookup[product_id]
            entry = (old_p.price, old_p.stock, product_id)
            idx = bisect.bisect_left(self.price_entries, entry)
            # Find exact entry
            while idx < len(self.price_entries):
                if self.price_entries[idx][2] == product_id:
                    self.price_entries.pop(idx)
                    break
                idx += 1
            del self.product_lookup[product_id]

    def query_range(
        self,
        min_price: Optional[float] = None,
        max_price: Optional[float] = None,
        in_stock_only: bool = True
    ) -> List[Product]:
        """
        Binary search on sorted price boundaries: O(log N + K)
        """
        if not self.price_entries:
            return []

        min_val = -float('inf') if min_price is None else min_price
        max_val = float('inf') if max_price is None else max_price

        # Binary search for lower bound
        dummy_low = (min_val, -1, "")
        start_idx = bisect.bisect_left(self.price_entries, dummy_low)

        matched: List[Product] = []
        for i in range(start_idx, len(self.price_entries)):
            price, stock, pid = self.price_entries[i]
            if price > max_val:
                break
            if in_stock_only and stock <= 0:
                continue
            matched.append(self.product_lookup[pid])

        return matched


# =====================================================================
# L11/T11 & L12/T12: Persistent Data Structure & Multi-Version History
# =====================================================================

class PersistentCatalogue:
    """
    Copy-on-write persistent version tree.
    Preserves full immutable history of catalogue state across updates.
    Allows time-travel queries:
    - Lookup product at version V
    - Query total inventory units & valuation at version V
    - Compare diffs between version V_a and V_b
    """
    def __init__(self, initial_products: Optional[List[Product]] = None):
        self.current_version: int = 1
        # version_map: version_number -> Dict[product_id, Product]
        self.version_map: Dict[int, Dict[str, Product]] = {}
        # snapshots: version_number -> VersionSnapshot
        self.snapshots: Dict[int, VersionSnapshot] = {}

        initial_map: Dict[str, Product] = {}
        if initial_products:
            for p in initial_products:
                initial_map[p.id] = Product(**p.to_dict())

        self.version_map[1] = initial_map
        self._record_snapshot(1, modified_id=None, change="Initial catalogue ingestion")

    def _record_snapshot(self, version: int, modified_id: Optional[str], change: str):
        v_dict = self.version_map[version]
        count = len(v_dict)
        total_units = sum(p.stock for p in v_dict.values())
        total_val = sum(p.price * p.stock for p in v_dict.values())

        # Simple checksum
        cat_hash = hex(abs(hash(tuple(sorted((p.id, p.price, p.stock) for p in v_dict.values())))))[2:10]

        snap = VersionSnapshot(
            version=version,
            timestamp=time.time(),
            product_count=count,
            total_inventory_units=total_units,
            total_inventory_value=round(total_val, 2),
            catalogue_hash=cat_hash,
            modified_product_id=modified_id,
            change_description=change
        )
        self.snapshots[version] = snap

    def update_product_inventory(self, product_id: str, new_stock: int, new_price: Optional[float] = None) -> int:
        """
        Creates a new version using copy-on-write path sharing.
        Only the modified product is duplicated; unchanged product references are shared.
        """
        prev_map = self.version_map[self.current_version]
        if product_id not in prev_map:
            raise KeyError(f"Product {product_id} not found in current catalogue.")

        old_p = prev_map[product_id]
        new_version = self.current_version + 1

        # Copy dictionary (references to other products remain shared)
        new_map = dict(prev_map)
        updated_p = Product(
            id=old_p.id,
            title=old_p.title,
            description=old_p.description,
            category_path=old_p.category_path,
            price=new_price if new_price is not None else old_p.price,
            stock=new_stock,
            version=new_version,
            embedding=old_p.embedding,
            fingerprint=old_p.fingerprint,
            created_at=old_p.created_at,
            updated_at=time.time()
        )
        new_map[product_id] = updated_p

        self.version_map[new_version] = new_map
        self.current_version = new_version

        change_desc = f"Stock updated from {old_p.stock} to {new_stock}"
        if new_price is not None and new_price != old_p.price:
            change_desc += f", price updated from {old_p.price} to {new_price}"

        self._record_snapshot(new_version, modified_id=product_id, change=change_desc)
        return new_version

    def get_product_at_version(self, product_id: str, version: Optional[int] = None) -> Optional[Product]:
        v = version if version is not None else self.current_version
        if v not in self.version_map:
            return None
        return self.version_map[v].get(product_id)

    def get_catalogue_at_version(self, version: Optional[int] = None) -> List[Product]:
        v = version if version is not None else self.current_version
        if v not in self.version_map:
            return []
        return list(self.version_map[v].values())

    def get_version_history(self) -> List[Dict[str, Any]]:
        results = []
        for v in sorted(self.snapshots.keys()):
            snap = self.snapshots[v]
            results.append({
                "version": snap.version,
                "timestamp": snap.timestamp,
                "product_count": snap.product_count,
                "total_inventory_units": snap.total_inventory_units,
                "total_inventory_value": snap.total_inventory_value,
                "catalogue_hash": snap.catalogue_hash,
                "modified_product_id": snap.modified_product_id,
                "change_description": snap.change_description
            })
        return results

    def diff_versions(self, v_old: int, v_new: int) -> Dict[str, Any]:
        """
        Compute differences between two catalogue versions.
        """
        if v_old not in self.version_map or v_new not in self.version_map:
            raise ValueError("Invalid version numbers requested.")

        old_map = self.version_map[v_old]
        new_map = self.version_map[v_new]

        added = []
        removed = []
        modified = []

        all_ids = set(old_map.keys()).union(new_map.keys())
        for pid in all_ids:
            if pid not in old_map:
                added.append(pid)
            elif pid not in new_map:
                removed.append(pid)
            else:
                p1, p2 = old_map[pid], new_map[pid]
                if p1.price != p2.price or p1.stock != p2.stock or p1.title != p2.title:
                    modified.append({
                        "product_id": pid,
                        "old_price": p1.price,
                        "new_price": p2.price,
                        "old_stock": p1.stock,
                        "new_stock": p2.stock
                    })

        return {
            "version_from": v_old,
            "version_to": v_new,
            "added_count": len(added),
            "removed_count": len(removed),
            "modified_count": len(modified),
            "modifications": modified
        }

