"""
ComfyUI nodes for browsing and selecting assets from RuiC-PoseAtlas.

Nodes:
  1. PoseAtlasComboBrowser  - Browse all 3 atlases & select Portrait + Costume + Pose together
  2. PoseAtlasSingleBrowser - Lightweight single-atlas asset browser & loader
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from .atlas_store import get_store

_POSE_GEOMETRY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pose_geometry.json")
_POSE_GEOMETRY_CACHE: Optional[Dict[str, str]] = None


def _load_pose_geometry() -> Dict[str, str]:
    """Load the built-in 288-pose neutral 3D geometric description dictionary."""
    global _POSE_GEOMETRY_CACHE
    if _POSE_GEOMETRY_CACHE is None:
        if os.path.isfile(_POSE_GEOMETRY_PATH):
            with open(_POSE_GEOMETRY_PATH, "r", encoding="utf-8") as f:
                _POSE_GEOMETRY_CACHE = json.load(f)
        else:
            _POSE_GEOMETRY_CACHE = {}
    return _POSE_GEOMETRY_CACHE


def _align_multiple(tensor: torch.Tensor, multiple: int = 32, max_side: int = 0) -> torch.Tensor:
    """Align [B, H, W, C] image tensor dimensions to a multiple of `multiple`, with optional max_side cap."""
    _, h, w, _ = tensor.shape
    scale = 1.0
    if max_side > 0 and max(h, w) > max_side:
        scale = max_side / float(max(h, w))
    new_h = max(multiple, int(round((h * scale) / multiple)) * multiple)
    new_w = max(multiple, int(round((w * scale) / multiple)) * multiple)
    if new_h == h and new_w == w:
        return tensor
    t = tensor.permute(0, 3, 1, 2)
    mode = "area" if (new_h <= h and new_w <= w) else "bilinear"
    if mode == "bilinear":
        out = F.interpolate(t, size=(new_h, new_w), mode=mode, align_corners=False)
    else:
        out = F.interpolate(t, size=(new_h, new_w), mode=mode)
    return out.permute(0, 2, 3, 1).contiguous()


ANGLE_EN = {
    "front": "front view",
    "diagonal": "three-quarter diagonal view",
    "side": "side profile view",
    "high": "high-angle view from above",
    "low": "low-angle view from below",
}

_POSE_CATEGORY_EN = [
    (("趴", "卧"), "lying down on the ground/surface"),
    (("坐",), "seated posture"),
    (("跪",), "kneeling posture"),
    (("蹲",), "squatting posture"),
    (("站", "立"), "standing posture"),
]


def _describe_pose_en(pose_meta: Optional[Dict[str, Any]], override: str = "") -> str:
    """Return a clean, neutral 3D geometric English pose description for Part 3.
    Priority:
      1. User's explicit `pose_prompt_override` (if non-empty)
      2. Built-in 288-pose `pose_geometry.json` dictionary (exact lookup by group_id, zero trigger words)
      3. Safe neutral fallback (category body-state + camera angle) for any future upstream poses
    """
    if not pose_meta:
        return ""
    angle = ANGLE_EN.get(pose_meta.get("angle") or "", pose_meta.get("angle") or "")
    custom = (override or "").strip()
    if custom:
        if angle and "view" not in custom.lower():
            return f"{custom}, {angle}"
        return custom

    geom_map = _load_pose_geometry()
    group_id = (pose_meta.get("group_id") or "").strip()
    if not group_id and ":" in str(pose_meta.get("id") or ""):
        group_id = str(pose_meta["id"]).split(":", 1)[0]

    geom = (geom_map.get(group_id) or "").strip()
    if geom:
        return f"{geom}, {angle}" if angle else geom

    # Fallback for any newly added upstream pose not yet in pose_geometry.json
    cat = (pose_meta.get("category") or "").strip()
    body_state = ""
    for keys, desc in _POSE_CATEGORY_EN:
        if any(k in cat for k in keys):
            body_state = desc
            break
    parts = [p for p in (body_state, angle) if p]
    return ", ".join(parts)


def _describe_costume_en(costume_meta: Optional[Dict[str, Any]]) -> str:
    """Turn PoseAtlas costume tags into a concrete English garment summary for Part 3."""
    if not costume_meta:
        return ""
    tags = [t.replace("-", " ") for t in (costume_meta.get("tags") or []) if t]
    return ", ".join(tags)


def _build_auto_prompt(
    has_portrait: bool,
    has_costume: bool,
    has_pose: bool,
    background_mode: str = "keep_scene",
    costume_meta: Optional[Dict[str, Any]] = None,
    pose_meta: Optional[Dict[str, Any]] = None,
    pose_mode: str = "depth",
    pose_prompt_override: str = "",
) -> str:
    """Build a concise (~85-120 word) native MiniMax-H3-Image <Picture N> / <Subject N> 3-part prompt.
    Concise prompts avoid drowning <Picture 2>/<Picture 3> in repetitive <Picture 1> preservation text
    when Enable PE? = false, while staying 100% style-agnostic (preserving 2D anime or photos alike)."""
    keep_scene = background_mode != "clean_studio"
    pose_desc = _describe_pose_en(pose_meta, override=pose_prompt_override) if has_pose else ""
    costume_desc = _describe_costume_en(costume_meta) if has_costume else ""

    # Case 0: Nothing selected from PoseAtlas
    if not (has_portrait or has_costume or has_pose):
        if keep_scene:
            return (
                "The character and scene in <Picture 1> is <Subject 1>. "
                "The target image faithfully preserves <Subject 1>. "
                "<Subject 1> is fully preserved."
            )
        return (
            "The character in <Picture 1> is <Subject 1>. "
            "The target image isolates only <Subject 1> against a clean neutral backdrop, "
            "with the background of <Picture 1> removed. "
            "<Subject 1> is fully preserved. "
            "In the target image, only <Subject 1> appears on a clean neutral backdrop in the exact original visual style of <Picture 1>."
        )

    # Case A: Portrait/face swap enabled -> promote <Picture 2> face to <Subject 1>
    if has_portrait:
        cloth_keep = "" if has_costume else ", exact clothing and accessories"
        pose_keep = "" if has_pose else ", body pose"
        defs = [
            "The face, identity, and hairstyle of the person in <Picture 2> is <Subject 1>.",
            f"The body below the neck, slender proportions, natural bust proportions{cloth_keep}{pose_keep}, and original visual style of the character in <Picture 1> is <Subject 2>.",
        ]
        pic_idx = 3
        subj_idx = 3
        c_subj = z_subj = bg_subj = None
        c_pic = z_pic = ""

        if has_costume:
            c_subj = f"<Subject {subj_idx}>"
            c_pic = f"<Picture {pic_idx}>"
            defs.append(f"The complete outfit in {c_pic} is {c_subj}.")
            pic_idx += 1
            subj_idx += 1
        if has_pose:
            z_subj = f"<Subject {subj_idx}>"
            z_pic = f"<Picture {pic_idx}>"
            defs.append(f"The full-body pose in {z_pic} is {z_subj}.")
            pic_idx += 1
            subj_idx += 1
        if keep_scene:
            bg_subj = f"<Subject {subj_idx}>"
            defs.append(f"The background of <Picture 1> is {bg_subj}.")

        extras = []
        if c_subj:
            extras.append(f"wearing {c_subj}")
        if z_subj:
            extras.append(f"reposed into {z_subj}")
        extra_str = f", {' and '.join(extras)}" if extras else ""

        if keep_scene:
            overview = (
                f"The target image shows the original head and face of <Picture 1> completely replaced by <Subject 1> "
                f"onto <Subject 2>{extra_str}, inside {bg_subj}, in the exact original art style of <Picture 1>."
            )
        else:
            overview = (
                f"The target image shows only the character with the original head and face of <Picture 1> completely replaced by <Subject 1> "
                f"onto <Subject 2>{extra_str}, against a clean neutral backdrop with the background of <Picture 1> removed, in the exact original art style of <Picture 1>."
            )

        rels = [
            "<Subject 1> is partially preserved, retaining the exact face and hairstyle from <Picture 2> while rescaled strictly to match the small natural head size, head-to-shoulder ratio, and neck width of <Picture 1> and rendered in the art style of <Picture 1>.",
        ]
        if not has_costume and not has_pose:
            rels.append("<Subject 2> is fully preserved.")
        else:
            ch = [x for x in ("clothing" if c_subj else "", "the entire body pose, arms, and legs" if z_subj else "") if x]
            keep_c = "" if c_subj else "exact clothing and accessories, "
            rels.append(
                f"<Subject 2> is partially preserved, retaining {keep_c}slender body proportions, natural bust proportions, and original art style while completely changing {' and '.join(ch)}."
            )
        if c_subj:
            rels.append(f"{c_subj} is an attribute transfer applied to <Subject 2>, refitted onto <Subject 2>'s slender frame in the art style of <Picture 1>.")
        if z_subj:
            rels.append(f"{z_subj} is a strong full-body pose transfer applied to <Subject 2>, replacing <Picture 1>'s stance with the exact torso angle, arm positions, and leg stance of {z_pic}.")
        if bg_subj:
            rels.append(f"{bg_subj} is fully preserved.")

        p3 = []
        if z_subj:
            p_det = f": {pose_desc}" if pose_desc else ""
            p3.append(f"In the target image, the character has completely moved out of <Picture 1>'s previous stance into the exact pose of {z_pic}{p_det}.")
        else:
            p3.append("In the target image, <Subject 1> fits strictly inside the original head dimensions and neck width above <Subject 2>.")
        if c_subj and costume_desc:
            p3.append(f"The character wears the complete outfit from {c_pic} ({costume_desc}) rendered in the exact art style of <Picture 1>.")
        elif not c_subj and z_subj:
            p3.append("The character remains fully dressed in the exact same clothing from <Picture 1>, naturally folding to fit the new pose.")
        if not keep_scene and not z_subj:
            p3.append("Only this single character appears on a clean neutral backdrop in the exact visual style of <Picture 1>.")
        return " ".join(defs + [overview] + rels + p3)

    # Case B: Portrait is NOT replaced -> preserve <Picture 1>'s character identity as <Subject 1>
    defs = ["The character in <Picture 1> is <Subject 1>."]
    pic_idx = 2
    subj_idx = 2
    c_subj = z_subj = bg_subj = None
    c_pic = z_pic = ""

    if has_costume:
        c_subj = f"<Subject {subj_idx}>"
        c_pic = f"<Picture {pic_idx}>"
        defs.append(f"The complete outfit in {c_pic} is {c_subj}.")
        pic_idx += 1
        subj_idx += 1
    if has_pose:
        z_subj = f"<Subject {subj_idx}>"
        z_pic = f"<Picture {pic_idx}>"
        defs.append(f"The full-body pose in {z_pic} is {z_subj}.")
        pic_idx += 1
        subj_idx += 1
    if keep_scene:
        bg_subj = f"<Subject {subj_idx}>"
        defs.append(f"The background of <Picture 1> is {bg_subj}.")

    actions = []
    if c_subj:
        actions.append(f"wearing {c_subj}")
    if z_subj:
        actions.append(f"reposed into {z_subj}")

    if keep_scene:
        overview = (
            f"The target image shows <Subject 1> {' and '.join(actions)} inside {bg_subj}, "
            "keeping the exact original art style and rendering of <Picture 1>."
        )
    else:
        overview = (
            f"The target image shows only <Subject 1> {' and '.join(actions)} against a clean neutral backdrop, "
            "with the background of <Picture 1> removed, keeping the exact original art style and rendering of <Picture 1>."
        )

    kept = ["exact face", "hair", "slender body proportions", "natural bust proportions", "original visual style"]
    changed = []
    if not c_subj:
        kept.append("exact clothing and accessories")
    else:
        changed.append("clothing")
    if not z_subj:
        kept.append("original body pose")
    else:
        changed.append("the entire body pose, torso angle, arm positions, and leg stance")

    rels = [
        f"<Subject 1> is partially preserved, retaining {', '.join(kept)} while completely changing {' and '.join(changed)}.",
    ]
    if c_subj:
        rels.append(f"{c_subj} is an attribute transfer applied to <Subject 1>, refitted onto <Subject 1>'s slender frame in the exact art style of <Picture 1>.")
    if z_subj:
        rels.append(f"{z_subj} is a strong full-body pose transfer applied to <Subject 1>, replacing <Picture 1>'s stance with the exact torso angle, arm positions, and leg stance of {z_pic}.")
    if bg_subj:
        rels.append(f"{bg_subj} is fully preserved.")

    p3 = []
    if z_subj:
        p_det = f": {pose_desc}" if pose_desc else ""
        p3.append(f"In the target image, <Subject 1> has completely moved out of <Picture 1>'s previous stance into the exact pose of {z_pic}{p_det}.")
    if c_subj and costume_desc:
        p3.append(f"<Subject 1> wears the complete outfit from {c_pic} ({costume_desc}) rendered in the exact art style of <Picture 1>.")
    elif not c_subj and z_subj:
        p3.append("<Subject 1> remains fully dressed in the exact same clothing from <Picture 1>, naturally folding to fit the new pose.")
    if not keep_scene and not z_subj:
        p3.append("Only <Subject 1> appears on a clean neutral backdrop in the exact visual style of <Picture 1>.")
    return " ".join(defs + [overview] + rels + p3)


def _format_meta(meta: Dict[str, Any] | None) -> Dict[str, Any] | None:
    if not meta:
        return None
    out: Dict[str, Any] = {
        "atlas": meta["atlas"],
        "id": meta["id"],
        "title": meta.get("title", ""),
        "width": meta.get("loaded_width", 0),
        "height": meta.get("loaded_height", 0),
    }
    if meta["atlas"] == "costume":
        out["category"] = meta.get("cat_zh", "")
        out["group"] = meta.get("group_zh", "")
        out["color"] = meta.get("color_zh", "")
        out["tags"] = meta.get("tags", [])
        out["tags_zh"] = meta.get("tags_zh", [])
    elif meta["atlas"] == "pose":
        out["series"] = meta.get("series_zh", "")
        out["category"] = meta.get("category", "")
        out["angle"] = meta.get("angle_zh", "")
        out["en"] = meta.get("en", "")
    elif meta["atlas"] == "portrait":
        out["section"] = meta.get("sec_zh", "")
        out["hair"] = meta.get("hair_zh", "")
        out["style"] = meta.get("style", "")
    return out


class PoseAtlasComboBrowser:
    """Browse all 4,345 RuiC-PoseAtlas assets and select Portrait + Costume + Pose together."""

    CATEGORY = "PoseAtlas Browser"
    FUNCTION = "load_combo"
    RETURN_TYPES = (
        "IMAGE",
        "IMAGE",
        "IMAGE",
        "MASK",
        "MASK",
        "MASK",
        "STRING",
        "STRING",
        "BOOLEAN",
        "STRING",
        "BOOLEAN",
        "BOOLEAN",
        "IMAGE",
        "IMAGE",
        "STRING",
        "IMAGE",
    )
    RETURN_NAMES = (
        "portrait",
        "costume",
        "pose",
        "portrait_mask",
        "costume_mask",
        "pose_mask",
        "selected_info",
        "costume_tags",
        "has_pose",
        "pose_name",
        "has_portrait",
        "has_costume",
        "ref_image_2",
        "ref_image_3",
        "auto_prompt",
        "ref_image_4",
    )

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "quality": (["full", "thumb"], {"default": "full"}),
                "portrait_id": ("STRING", {"default": "", "multiline": False}),
                "costume_id": ("STRING", {"default": "", "multiline": False}),
                "pose_id": ("STRING", {"default": "", "multiline": False}),
            },
            "optional": {
                "pose_mode": (["depth", "lineart"], {"default": "depth"}),
                "background_mode": (["keep_scene", "clean_studio"], {"default": "keep_scene"}),
                "pose_prompt_override": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "可选：留空则自动使用内置 288 组纯几何动作词典；填入英文几何动作描述可临时覆盖当前姿势说明",
                    },
                ),
            },
        }

    @classmethod
    def IS_CHANGED(
        cls,
        quality="full",
        portrait_id="",
        costume_id="",
        pose_id="",
        pose_mode="depth",
        background_mode="keep_scene",
        pose_prompt_override="",
    ):
        return f"{quality}|{portrait_id}|{costume_id}|{pose_id}|{pose_mode}|{background_mode}|{pose_prompt_override}"

    def load_combo(
        self,
        quality: str = "full",
        portrait_id: str = "",
        costume_id: str = "",
        pose_id: str = "",
        pose_mode: str = "depth",
        background_mode: str = "keep_scene",
        pose_prompt_override: str = "",
    ) -> Tuple[Any, ...]:
        store = get_store()
        p_img, p_mask, p_meta = store.load_tensor("portrait", portrait_id, quality=quality)
        c_img, c_mask, c_meta = store.load_tensor("costume", costume_id, quality=quality)
        z_img, z_mask, z_meta = store.load_tensor("pose", pose_id, quality=quality, pose_mode=pose_mode)

        info = {
            "portrait": _format_meta(p_meta),
            "costume": _format_meta(c_meta),
            "pose": _format_meta(z_meta),
        }
        costume_tags = ""
        if c_meta:
            zh_tags = ", ".join(c_meta.get("tags_zh", []))
            en_tags = ", ".join(c_meta.get("tags", []))
            costume_tags = f"{zh_tags} ({en_tags})" if zh_tags else en_tags

        has_pose = z_meta is not None
        has_portrait = p_meta is not None
        has_costume = c_meta is not None
        pose_name = ""
        if z_meta:
            pose_name = f"{z_meta.get('zh', '')}（{z_meta.get('category', '')}・{z_meta.get('angle_zh', '')}）"

        # Pack active PoseAtlas references sequentially into <Picture 2>, <Picture 3>, <Picture 4>
        # while <Picture 1> ALWAYS remains the user's uploaded base image (LoadImage):
        packed: list[torch.Tensor] = []
        if has_portrait:
            packed.append(_align_multiple(p_img, 32, max_side=1024))
        if has_costume:
            packed.append(_align_multiple(c_img, 32))
        if has_pose:
            packed.append(_align_multiple(z_img, 32))

        ref_image_2: Optional[torch.Tensor] = packed[0] if len(packed) >= 1 else None
        ref_image_3: Optional[torch.Tensor] = packed[1] if len(packed) >= 2 else None
        ref_image_4: Optional[torch.Tensor] = packed[2] if len(packed) >= 3 else None

        auto_prompt = _build_auto_prompt(
            has_portrait=has_portrait,
            has_costume=has_costume,
            has_pose=has_pose,
            background_mode=background_mode,
            costume_meta=c_meta,
            pose_meta=z_meta,
            pose_mode=pose_mode,
            pose_prompt_override=pose_prompt_override,
        )

        return (
            p_img,
            c_img,
            z_img,
            p_mask,
            c_mask,
            z_mask,
            json.dumps(info, ensure_ascii=False, indent=2),
            costume_tags,
            has_pose,
            pose_name,
            has_portrait,
            has_costume,
            ref_image_2,
            ref_image_3,
            auto_prompt,
            ref_image_4,
        )


class PoseAtlasSingleBrowser:
    """Browse any single RuiC-PoseAtlas collection (costume / pose / portrait) and output one asset."""

    CATEGORY = "PoseAtlas Browser"
    FUNCTION = "load_single"
    RETURN_TYPES = ("IMAGE", "MASK", "STRING", "STRING")
    RETURN_NAMES = ("image", "mask", "asset_id", "asset_info")

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "atlas": (["costume", "pose", "portrait"], {"default": "costume"}),
                "asset_id": ("STRING", {"default": "", "multiline": False}),
                "quality": (["full", "thumb"], {"default": "full"}),
            }
        }

    @classmethod
    def IS_CHANGED(cls, atlas="costume", asset_id="", quality="full"):
        return f"{atlas}|{asset_id}|{quality}"

    def load_single(
        self,
        atlas: str = "costume",
        asset_id: str = "",
        quality: str = "full",
    ) -> Tuple[Any, ...]:
        store = get_store()
        img, mask, meta = store.load_tensor(atlas, asset_id, quality=quality)
        info = _format_meta(meta)
        return (
            img,
            mask,
            meta["id"] if meta else "",
            json.dumps(info, ensure_ascii=False, indent=2) if info else "{}",
        )


NODE_CLASS_MAPPINGS = {
    "PoseAtlasComboBrowser": PoseAtlasComboBrowser,
    "PoseAtlasSingleBrowser": PoseAtlasSingleBrowser,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PoseAtlasComboBrowser": "PoseAtlas 全图鉴多选浏览器",
    "PoseAtlasSingleBrowser": "PoseAtlas 单图鉴浏览器",
}
