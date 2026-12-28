"""
RuiC-PoseAtlas data store, multi-CDN downloader, and local disk cache.

Supports all three atlases from https://github.com/HRuiCcc/RuiC-PoseAtlas:
  - pose     : 288 groups / 1,439 multi-angle mannequin line-art images
  - costume  : 1,407 person-free full-body outfit images with 86 trilingual tags
  - portrait : 1,499 AI portrait images (893 face + 606 styling)
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(PLUGIN_DIR, ".cache")
DATA_CACHE_DIR = os.path.join(CACHE_DIR, "data")
IMG_CACHE_DIR = os.path.join(CACHE_DIR, "images")

CATALOG_TTL_SECONDS = 7 * 24 * 3600  # 7 days
HTTP_TIMEOUT = 25
USER_AGENT = "Mozilla/5.0 (compatible; ComfyUI-PoseAtlas-Browser/1.0)"

CDN_BASES = [
    "https://cdn.jsdelivr.net/gh/HRuiCcc/RuiC-PoseAtlas@main/",
    "https://hruiccc.github.io/RuiC-PoseAtlas/",
    "https://raw.githubusercontent.com/HRuiCcc/RuiC-PoseAtlas/main/",
]
POSE_DEPTH_BASE = "https://ai-pose-depth-gallery.pages.dev/img/"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

# 86 trilingual tags from RuiC-PoseAtlas assets/js/costume-tags.js
COSTUME_TAG_NAMES: Dict[str, Dict[str, str]] = {
    "bag": {"zh": "包袋", "en": "Bag", "ja": "バッグ"},
    "mini": {"zh": "迷你", "en": "Mini", "ja": "ミニ"},
    "black": {"zh": "黑色", "en": "Black", "ja": "黒"},
    "skirt": {"zh": "半身裙", "en": "Skirt", "ja": "スカート"},
    "knit": {"zh": "针织", "en": "Knit", "ja": "ニット"},
    "dress": {"zh": "连衣裙", "en": "Dress", "ja": "ワンピース"},
    "boots": {"zh": "靴子", "en": "Boots", "ja": "ブーツ"},
    "socks": {"zh": "袜子", "en": "Socks", "ja": "靴下"},
    "lace": {"zh": "蕾丝", "en": "Lace", "ja": "レース"},
    "white": {"zh": "白色", "en": "White", "ja": "白"},
    "ribbon": {"zh": "蝴蝶结", "en": "Ribbon", "ja": "リボン"},
    "sandals": {"zh": "凉鞋", "en": "Sandals", "ja": "サンダル"},
    "leather": {"zh": "皮革", "en": "Leather", "ja": "レザー"},
    "stockings": {"zh": "丝袜", "en": "Stockings", "ja": "ストッキング"},
    "brown": {"zh": "棕色", "en": "Brown", "ja": "ブラウン"},
    "camisole": {"zh": "吊带", "en": "Camisole", "ja": "キャミソール"},
    "tights": {"zh": "连裤袜", "en": "Tights", "ja": "タイツ"},
    "cardigan": {"zh": "开衫", "en": "Cardigan", "ja": "カーディガン"},
    "necklace": {"zh": "项链", "en": "Necklace", "ja": "ネックレス"},
    "ivory": {"zh": "象牙白", "en": "Ivory", "ja": "アイボリー"},
    "satin": {"zh": "缎面", "en": "Satin", "ja": "サテン"},
    "pants": {"zh": "长裤", "en": "Pants", "ja": "パンツ"},
    "jacket": {"zh": "夹克", "en": "Jacket", "ja": "ジャケット"},
    "heels": {"zh": "高跟鞋", "en": "Heels", "ja": "ヒール"},
    "shorts": {"zh": "短裤", "en": "Shorts", "ja": "ショートパンツ"},
    "beige": {"zh": "米色", "en": "Beige", "ja": "ベージュ"},
    "grey": {"zh": "灰色", "en": "Grey", "ja": "グレー"},
    "denim": {"zh": "牛仔", "en": "Denim", "ja": "デニム"},
    "pleated": {"zh": "百褶", "en": "Pleated", "ja": "プリーツ"},
    "red": {"zh": "红色", "en": "Red", "ja": "レッド"},
    "gold": {"zh": "金色", "en": "Gold", "ja": "ゴールド"},
    "blue": {"zh": "蓝色", "en": "Blue", "ja": "ブルー"},
    "shirt": {"zh": "衬衫", "en": "Shirt", "ja": "シャツ"},
    "fur": {"zh": "毛皮", "en": "Fur", "ja": "ファー"},
    "navy": {"zh": "藏青", "en": "Navy", "ja": "ネイビー"},
    "silver": {"zh": "银色", "en": "Silver", "ja": "シルバー"},
    "frill": {"zh": "荷叶边", "en": "Frill", "ja": "フリル"},
    "choker": {"zh": "颈饰", "en": "Choker", "ja": "チョーカー"},
    "midi": {"zh": "中长", "en": "Midi", "ja": "ミディ"},
    "coat": {"zh": "大衣", "en": "Coat", "ja": "コート"},
    "bra": {"zh": "文胸", "en": "Bra", "ja": "ブラ"},
    "briefs": {"zh": "内裤", "en": "Briefs", "ja": "ショーツ"},
    "pink": {"zh": "粉色", "en": "Pink", "ja": "ピンク"},
    "sneakers": {"zh": "运动鞋", "en": "Sneakers", "ja": "スニーカー"},
    "suede": {"zh": "麂皮", "en": "Suede", "ja": "スエード"},
    "green": {"zh": "绿色", "en": "Green", "ja": "グリーン"},
    "blouse": {"zh": "女式衬衫", "en": "Blouse", "ja": "ブラウス"},
    "tote": {"zh": "托特包", "en": "Tote", "ja": "トート"},
    "loafers": {"zh": "乐福鞋", "en": "Loafers", "ja": "ローファー"},
    "belt": {"zh": "腰带", "en": "Belt", "ja": "ベルト"},
    "mint": {"zh": "薄荷绿", "en": "Mint", "ja": "ミント"},
    "hat": {"zh": "帽子", "en": "Hat", "ja": "ハット"},
    "jeans": {"zh": "牛仔裤", "en": "Jeans", "ja": "ジーンズ"},
    "wool": {"zh": "羊毛", "en": "Wool", "ja": "ウール"},
    "cream": {"zh": "奶油色", "en": "Cream", "ja": "クリーム"},
    "headband": {"zh": "发带", "en": "Headband", "ja": "ヘアバンド"},
    "floral": {"zh": "碎花", "en": "Floral", "ja": "花柄"},
    "corset": {"zh": "束腰", "en": "Corset", "ja": "コルセット"},
    "velvet": {"zh": "天鹅绒", "en": "Velvet", "ja": "ベルベット"},
    "pumps": {"zh": "单鞋", "en": "Pumps", "ja": "パンプス"},
    "gloves": {"zh": "手套", "en": "Gloves", "ja": "手袋"},
    "turtleneck": {"zh": "高领", "en": "Turtleneck", "ja": "タートルネック"},
    "sunglasses": {"zh": "墨镜", "en": "Sunglasses", "ja": "サングラス"},
    "yellow": {"zh": "黄色", "en": "Yellow", "ja": "イエロー"},
    "khaki": {"zh": "卡其", "en": "Khaki", "ja": "カーキ"},
    "burgundy": {"zh": "酒红", "en": "Burgundy", "ja": "バーガンディ"},
    "orange": {"zh": "橙色", "en": "Orange", "ja": "オレンジ"},
    "corduroy": {"zh": "灯芯绒", "en": "Corduroy", "ja": "コーデュロイ"},
    "scarf": {"zh": "围巾", "en": "Scarf", "ja": "スカーフ"},
    "robe": {"zh": "长袍", "en": "Robe", "ja": "ローブ"},
    "swimsuit": {"zh": "泳装", "en": "Swimsuit", "ja": "水着"},
    "sweater": {"zh": "毛衣", "en": "Sweater", "ja": "セーター"},
    "chiffon": {"zh": "雪纺", "en": "Chiffon", "ja": "シフォン"},
    "olive": {"zh": "橄榄绿", "en": "Olive", "ja": "オリーブ"},
    "tulle": {"zh": "薄纱", "en": "Tulle", "ja": "チュール"},
    "mesh": {"zh": "网纱", "en": "Mesh", "ja": "メッシュ"},
    "beret": {"zh": "贝雷帽", "en": "Beret", "ja": "ベレー帽"},
    "vest": {"zh": "马甲", "en": "Vest", "ja": "ベスト"},
    "hoodie": {"zh": "连帽衫", "en": "Hoodie", "ja": "パーカー"},
    "apron": {"zh": "围裙", "en": "Apron", "ja": "エプロン"},
    "maxi": {"zh": "及踝", "en": "Maxi", "ja": "マキシ"},
    "polka-dot": {"zh": "波点", "en": "Polka dot", "ja": "ドット"},
    "lavender": {"zh": "薰衣草紫", "en": "Lavender", "ja": "ラベンダー"},
    "beanie": {"zh": "针织帽", "en": "Beanie", "ja": "ニット帽"},
    "muffler": {"zh": "厚围巾", "en": "Muffler", "ja": "マフラー"},
    "purple": {"zh": "紫色", "en": "Purple", "ja": "パープル"},
}

ANGLE_ZH = {
    "front": "正面",
    "diagonal": "斜侧",
    "side": "侧面",
    "high": "俯视",
    "low": "仰视",
}


def _atomic_write(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{threading.get_ident()}.part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def _download_bytes(urls: List[str], timeout: int = HTTP_TIMEOUT) -> bytes:
    last_err: Optional[Exception] = None
    for url in urls:
        if not url:
            continue
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
                if data:
                    return data
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            continue
    raise RuntimeError(f"Failed to download from all mirrors ({urls}): {last_err}")


def _cdn_urls(rel_path: str) -> List[str]:
    clean = rel_path.lstrip("/")
    return [base + clean for base in CDN_BASES]


def _mime_for_path(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".webp":
        return "image/webp"
    if ext in (".jpg", ".jpeg"):
        return "image/jpeg"
    return "image/png"


class AtlasStore:
    """Thread-safe manager for all RuiC-PoseAtlas catalogs and image assets."""

    def __init__(self, cache_dir: Optional[str] = None) -> None:
        self.cache_dir = cache_dir or CACHE_DIR
        self.data_dir = os.path.join(self.cache_dir, "data")
        self.img_dir = os.path.join(self.cache_dir, "images")
        self._lock = threading.RLock()
        self._catalog: Optional[Dict[str, Any]] = None
        # Lookup tables: (atlas, asset_id) -> item dict
        self._by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def _load_json_file(self, rel_path: str, force_refresh: bool = False) -> Dict[str, Any]:
        filename = os.path.basename(rel_path)
        local_path = os.path.join(self.data_dir, filename)

        if not force_refresh and os.path.isfile(local_path):
            age = time.time() - os.path.getmtime(local_path)
            if age < CATALOG_TTL_SECONDS:
                with open(local_path, "r", encoding="utf-8") as f:
                    return json.load(f)

        try:
            raw = _download_bytes(_cdn_urls(rel_path))
            parsed = json.loads(raw.decode("utf-8"))
            _atomic_write(local_path, raw)
            return parsed
        except Exception:
            # Offline fallback to stale cache if available
            if os.path.isfile(local_path):
                with open(local_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            raise

    def get_catalog(self, force_refresh: bool = False) -> Dict[str, Any]:
        with self._lock:
            if self._catalog is not None and not force_refresh:
                return self._catalog

            poses_raw = self._load_json_file("data/poses.json", force_refresh=force_refresh)
            costumes_raw = self._load_json_file("data/costumes.json", force_refresh=force_refresh)
            faces_raw = self._load_json_file("data/faces.json", force_refresh=force_refresh)

            catalog = self._normalize_catalog(poses_raw, costumes_raw, faces_raw)
            self._catalog = catalog
            self._rebuild_index(catalog)
            return catalog

    def _normalize_catalog(
        self,
        poses_raw: Dict[str, Any],
        costumes_raw: Dict[str, Any],
        faces_raw: Dict[str, Any],
    ) -> Dict[str, Any]:
        # --- Costumes (1,407) ---
        costumes: List[Dict[str, Any]] = []
        cat_names = {
            c["key"]: c.get("names", {}).get("zh", c["key"])
            for c in costumes_raw.get("categories", [])
        }
        group_names = {
            g["key"]: g.get("names", {}).get("zh", g["key"])
            for g in costumes_raw.get("groups", [])
        }

        for c in costumes_raw.get("costumes", []):
            tags = c.get("tags", [])
            tags_zh = [COSTUME_TAG_NAMES.get(t, {}).get("zh", t) for t in tags]
            tags_ja = [COSTUME_TAG_NAMES.get(t, {}).get("ja", "") for t in tags]
            color_key = c.get("color", "")
            color_zh = COSTUME_TAG_NAMES.get(color_key, {}).get("zh", color_key)
            search_parts = [
                c["id"],
                c.get("cat", ""),
                cat_names.get(c.get("cat", ""), ""),
                c.get("group", ""),
                group_names.get(c.get("group", ""), ""),
                color_key,
                color_zh,
                " ".join(tags),
                " ".join(tags_zh),
                " ".join(tags_ja),
            ]
            costumes.append({
                "id": c["id"],
                "atlas": "costume",
                "title": f"{c['id']} · {' / '.join(tags_zh[:4])}",
                "cat": c.get("cat", ""),
                "cat_zh": cat_names.get(c.get("cat", ""), c.get("cat", "")),
                "group": c.get("group", ""),
                "group_zh": group_names.get(c.get("group", ""), c.get("group", "")),
                "color": color_key,
                "color_zh": color_zh,
                "main": c.get("main", ""),
                "tags": tags,
                "tags_zh": tags_zh,
                "thumb": c.get("thumb", ""),
                "full": c.get("image", ""),
                "search": " ".join(search_parts).lower(),
            })

        # --- Poses (288 groups / 1,439 variants) ---
        series_short = {
            s["key"]: s.get("short", {}).get("zh", s.get("names", {}).get("zh", s["key"]))
            for s in poses_raw.get("series", [])
        }
        poses: List[Dict[str, Any]] = []
        pose_groups: List[Dict[str, Any]] = []

        for p in poses_raw.get("poses", []):
            names = p.get("names", {})
            zh = names.get("zh", p["id"])
            en = names.get("en", "")
            ja = names.get("ja", "")
            series = p.get("series", "")
            series_zh = series_short.get(series, series)
            category = p.get("category", "")
            no = p.get("no", "")
            variants_out = []

            for v in p.get("variants", []):
                angle = v.get("angle", "front")
                angle_zh = ANGLE_ZH.get(angle, angle)
                vid = f"{p['id']}:{angle}"
                search_str = f"{vid} {p['id']} {no} {zh} {en} {ja} {series} {series_zh} {category} {angle} {angle_zh}".lower()
                item = {
                    "id": vid,
                    "group_id": p["id"],
                    "atlas": "pose",
                    "no": no,
                    "title": f"{zh}（{angle_zh}）",
                    "zh": zh,
                    "en": en,
                    "ja": ja,
                    "series": series,
                    "series_zh": series_zh,
                    "category": category,
                    "angle": angle,
                    "angle_zh": angle_zh,
                    "thumb": v.get("thumb", ""),
                    "full": v.get("full", ""),
                    "search": search_str,
                }
                poses.append(item)
                variants_out.append({
                    "id": vid,
                    "angle": angle,
                    "angle_zh": angle_zh,
                    "thumb": v.get("thumb", ""),
                    "full": v.get("full", ""),
                })

            pose_groups.append({
                "id": p["id"],
                "no": no,
                "zh": zh,
                "en": en,
                "ja": ja,
                "series": series,
                "series_zh": series_zh,
                "category": category,
                "variants": variants_out,
                "search": f"{p['id']} {no} {zh} {en} {ja} {series} {series_zh} {category}".lower(),
            })

        # --- Portraits (1,499) ---
        sec_names = {
            s["key"]: s.get("names", {}).get("zh", s["key"])
            for s in faces_raw.get("sections", [])
        }
        hair_names = {
            h["key"]: h.get("names", {}).get("zh", h["key"])
            for h in faces_raw.get("hairs", [])
        }
        portraits: List[Dict[str, Any]] = []
        for img in faces_raw.get("images", []):
            sec = img.get("sec", "")
            hair = img.get("hair", "")
            style = img.get("style", "") or ""
            sec_zh = sec_names.get(sec, sec)
            hair_zh = hair_names.get(hair, hair)
            title = f"{img['id']} · {sec_zh} · {hair_zh}"
            if style:
                title += f" · {style}"
            search_str = f"{img['id']} {sec} {sec_zh} {hair} {hair_zh} {style}".lower()
            portraits.append({
                "id": img["id"],
                "atlas": "portrait",
                "title": title,
                "sec": sec,
                "sec_zh": sec_zh,
                "hair": hair,
                "hair_zh": hair_zh,
                "style": style,
                "w": img.get("w", 0),
                "h": img.get("h", 0),
                "thumb": img.get("thumb", ""),
                "thumb_remote": img.get("thumb_remote", ""),
                "full": img.get("full", ""),
                "full_remote": img.get("full_remote", ""),
                "search": search_str,
            })

        return {
            "totals": {
                "costume": len(costumes),
                "pose": len(poses),
                "pose_groups": len(pose_groups),
                "portrait": len(portraits),
                "all": len(costumes) + len(poses) + len(portraits),
            },
            "filters": {
                "costume": {
                    "categories": [
                        {"key": c["key"], "label": c.get("names", {}).get("zh", c["key"]), "count": c.get("count", 0)}
                        for c in costumes_raw.get("categories", [])
                    ],
                    "groups": [
                        {"key": g["key"], "label": g.get("names", {}).get("zh", g["key"]), "count": g.get("count", 0)}
                        for g in costumes_raw.get("groups", [])
                    ],
                    "colors": [
                        {
                            "key": c["key"],
                            "label": COSTUME_TAG_NAMES.get(c["key"], {}).get("zh", c["key"]),
                            "count": c.get("count", 0),
                        }
                        for c in costumes_raw.get("colors", [])
                    ],
                },
                "pose": {
                    "series": [
                        {
                            "key": s["key"],
                            "label": s.get("short", {}).get("zh", s.get("names", {}).get("zh", s["key"])),
                            "count": s.get("poseCount", 0),
                        }
                        for s in poses_raw.get("series", [])
                    ],
                    "categories": [
                        {"key": c["key"], "label": c.get("names", {}).get("zh", c["key"])}
                        for c in poses_raw.get("categories", [])
                    ],
                    "angles": [
                        {"key": a["key"], "label": a.get("names", {}).get("zh", a["key"])}
                        for a in poses_raw.get("angles", [])
                    ],
                },
                "portrait": {
                    "sections": [
                        {"key": s["key"], "label": s.get("names", {}).get("zh", s["key"])}
                        for s in faces_raw.get("sections", [])
                    ],
                    "hairs": [
                        {"key": h["key"], "label": h.get("names", {}).get("zh", h["key"])}
                        for h in faces_raw.get("hairs", [])
                    ],
                },
            },
            "costumes": costumes,
            "poses": poses,
            "pose_groups": pose_groups,
            "portraits": portraits,
        }

    def _rebuild_index(self, catalog: Dict[str, Any]) -> None:
        idx: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for item in catalog["costumes"]:
            idx[("costume", item["id"])] = item
        for item in catalog["poses"]:
            idx[("pose", item["id"])] = item
            # Also allow referencing a pose group ID without ":angle" (defaults to first variant)
            gkey = ("pose", item["group_id"])
            if gkey not in idx:
                idx[gkey] = item
        for item in catalog["portraits"]:
            idx[("portrait", item["id"])] = item
        self._by_key = idx

    def resolve_item(self, atlas: str, asset_id: str) -> Optional[Dict[str, Any]]:
        if not asset_id or not str(asset_id).strip():
            return None
        self.get_catalog()
        return self._by_key.get((atlas, str(asset_id).strip()))

    def _candidate_urls(self, item: Dict[str, Any], quality: str, pose_mode: str = "lineart") -> Tuple[str, List[str]]:
        atlas = item["atlas"]
        want_thumb = quality == "thumb"
        if atlas == "portrait":
            if want_thumb:
                rel = item.get("thumb", "")
                urls = _cdn_urls(rel) if rel else []
                if item.get("thumb_remote"):
                    urls.append(item["thumb_remote"])
                return rel or f"portrait/thumbs/{item['id']}.webp", urls
            # Full portraits are served from full_remote (not stored in GitHub repo)
            rel = item.get("full", "") or f"portrait/img/{item['id']}.png"
            urls = []
            if item.get("full_remote"):
                urls.append(item["full_remote"])
            if item.get("thumb"):
                urls.extend(_cdn_urls(item["thumb"]))
            return rel, urls

        if atlas == "pose" and pose_mode == "depth" and not want_thumb:
            full_rel = item.get("full", "")
            stem = os.path.splitext(os.path.basename(full_rel))[0]
            if stem:
                depth_rel = f"depth/img/{stem}.png"
                return depth_rel, [f"{POSE_DEPTH_BASE}{stem}.png"]

        rel = item.get("thumb", "") if want_thumb else item.get("full", "")
        if not rel:
            rel = item.get("full", "") or item.get("thumb", "")
        return rel, _cdn_urls(rel)

    def fetch_image_path(
        self,
        atlas: str,
        asset_id: str,
        quality: str = "full",
        pose_mode: str = "lineart",
    ) -> Tuple[str, str, Dict[str, Any]]:
        """Download (if needed) and return (local_path, mime_type, item_meta)."""
        item = self.resolve_item(atlas, asset_id)
        if item is None:
            raise KeyError(f"Asset not found: atlas={atlas}, id={asset_id}")

        rel, urls = self._candidate_urls(item, quality, pose_mode=pose_mode)
        safe_rel = rel.lstrip("/").replace("..", "")
        local_path = os.path.join(self.img_dir, safe_rel.replace("/", os.sep))

        if not os.path.isfile(local_path) or os.path.getsize(local_path) < 64:
            try:
                raw = _download_bytes(urls)
                if atlas == "pose" and pose_mode == "depth" and not raw.startswith(PNG_MAGIC):
                    raise ValueError("Depth map source did not return a valid PNG")
                _atomic_write(local_path, raw)
            except Exception:
                if atlas == "pose" and pose_mode == "depth":
                    # Graceful fallback to lineart if depth map is unavailable
                    return self.fetch_image_path(atlas, asset_id, quality=quality, pose_mode="lineart")
                raise

        return local_path, _mime_for_path(local_path), item

    def load_tensor(
        self,
        atlas: str,
        asset_id: str,
        quality: str = "full",
        pose_mode: str = "lineart",
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Dict[str, Any]]]:
        """Load asset as ComfyUI (IMAGE [1,H,W,3], MASK [1,H,W], meta). Returns 1x1 placeholder if empty."""
        if not asset_id or not str(asset_id).strip():
            return (
                torch.zeros((1, 1, 1, 3), dtype=torch.float32),
                torch.ones((1, 1, 1), dtype=torch.float32),
                None,
            )

        path, _, item = self.fetch_image_path(atlas, asset_id, quality=quality, pose_mode=pose_mode)
        with Image.open(path) as img:
            img.load()
            has_alpha = img.mode in ("RGBA", "LA") or (
                img.mode == "P" and "transparency" in img.info
            )
            if has_alpha:
                alpha = np.array(img.convert("RGBA").split()[-1], dtype=np.float32) / 255.0
            else:
                alpha = np.ones((img.height, img.width), dtype=np.float32)

            rgb = np.array(img.convert("RGB"), dtype=np.float32) / 255.0
            meta = dict(item)
            meta["loaded_width"] = img.width
            meta["loaded_height"] = img.height

        return torch.from_numpy(rgb)[None, ...], torch.from_numpy(alpha)[None, ...], meta


_STORE_SINGLETON: Optional[AtlasStore] = None


def get_store() -> AtlasStore:
    global _STORE_SINGLETON
    if _STORE_SINGLETON is None:
        _STORE_SINGLETON = AtlasStore()
    return _STORE_SINGLETON
