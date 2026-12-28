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


def _classify_pose_regime(pose_meta: Optional[Dict[str, Any]], pose_desc: str = "") -> str:
    """Classify a pose into its physical ground-contact regime for scene grounding."""
    if not pose_meta:
        return "none"
    series = (pose_meta.get("series") or "").strip()
    if series == "duo":
        return "duo"
    if series == "upper":
        return "upper"
    g = (pose_desc or "").lower()
    if any(w in g for w in ("lying", "supine", "prone", "shoulder stand", "plow inversion", "tucked inversion", "folded inversion")):
        return "lying"
    if any(w in g for w in ("kneeling", "all fours", "hands and knees", "reverse tabletop", "wheel bridge")):
        return "kneeling_allfours"
    if any(w in g for w in ("crouching", "squat")):
        return "squatting"
    if any(w in g for w in ("sitting", "seated", "w-sit", "split")):
        return "sitting"
    if "standing" in g:
        return "standing"
    cat = (pose_meta.get("category") or "").strip()
    if any(k in cat for k in ("趴", "卧")):
        return "lying"
    if "跪" in cat:
        return "kneeling_allfours"
    if "蹲" in cat:
        return "squatting"
    if "坐" in cat:
        return "sitting"
    return "standing"


def _grounding_clause(regime: str, char_ref: str, bg_subj: str, for_fusion: bool = False) -> str:
    """Return a concise pose-specific physical grounding & perspective clause for keep_scene / fusion (CFG=1.0 safe)."""
    if regime == "lying":
        return (
            f"{char_ref} rests lowered flat onto the actual floor, ground, bed, or horizontal surface of {bg_subj} "
            f"at matching perspective scale under gravity, casting grounded contact shadows underneath."
        )
    if regime == "sitting":
        return (
            f"{char_ref} sits lowered directly onto the actual floor, ground, bed, sofa, or seat of {bg_subj} "
            f"at matching perspective scale, hips and legs bearing weight with grounded contact shadows underneath."
        )
    if regime == "kneeling_allfours":
        return (
            f"{char_ref} kneels lowered directly onto the actual floor, ground, or bed of {bg_subj} "
            f"at matching perspective scale, knees and supporting limbs bearing weight with grounded contact shadows underneath."
        )
    if regime == "squatting":
        return (
            f"{char_ref} squats lowered to floor level in {bg_subj} at matching perspective scale, "
            f"feet planted firmly on the real ground plane with grounded contact shadows beneath."
        )
    if regime == "upper":
        if for_fusion:
            return (
                f"{char_ref} is placed naturally in the foreground of {bg_subj} at realistic perspective scale "
                f"with matching directional lighting and soft ambient shadows."
            )
        return (
            f"{char_ref} stays anchored at the same grounded position and perspective scale in {bg_subj} as <Picture 1>, "
            f"updating only the upper body, arms, and head angle."
        )
    return (
        f"{char_ref} stands at matching perspective scale in {bg_subj}, "
        f"feet planted firmly on the real floor or ground plane with grounded contact shadows beneath."
    )


def _style_tokens(style_mode: str = "match_source") -> Dict[str, str]:
    """Return CFG=1.0-safe style phrasing for match_source (100% neutral), photorealistic, or anime_2d.
    For photorealistic / anime_2d, explicitly transforms BOTH character AND background scene into the target
    medium (never saying 'retaining style of <Picture 1>' or 'fully preserved' on the background)."""
    mode = (style_mode or "match_source").strip()
    if mode == "photorealistic":
        return {
            "is_override": "1",
            "bg_def_style": "layout and lighting",
            "bg_transform": "while completely transforming the entire environment, walls, furniture, floor, and lighting into a crisp real-life photograph with authentic real-world textures and natural photographic lighting",
            "of_p1": "crisp real-life photorealistic photograph style with natural skin texture, realistic fabric weave, real-world scene textures, and authentic photographic lighting",
            "face_restyle": "completely rendered as a crisp real-life photograph with natural human skin texture, realistic hair strands, and authentic photographic lighting",
            "body_keep": "natural proportions",
            "costume_restyle": "completely rendered as a real-life photograph with natural fabric weave and authentic lighting",
            "fusion_overview": "with both the entire scene <Subject 1> and <Subject 2> unified as a crisp real-life photograph with natural human skin texture, realistic real-world surfaces, and authentic photographic lighting",
            "fusion_s1_keep": "real-world photographic materials and natural lighting",
            "fusion_s2_match": "completely rendered as a crisp real-life photograph with natural skin texture, realistic fabric, matching scale, directional lighting, and color tone",
            "fusion_p3_style": "rendered seamlessly as a crisp real-life photograph matching <Subject 1>'s real-world textures and natural lighting",
            "s4_s3_def": "The real-life photographic style, natural human skin texture, realistic eye reflections, fine hair strands, and directional photographic lighting of <Picture 1> is <Subject 3>.",
            "s4_overview_verb": "rendered photorealistically in <Subject 3>",
            "s4_s1_restyle": "rendered photorealistically in <Subject 3>",
            "s4_s3_apply": "rendering <Subject 1>'s face, eyes, natural skin texture, and realistic hair strands strictly as a crisp real-life photograph matching <Picture 1>'s lighting and camera tone",
            "s4_p3_match": "matches the exact real-life photographic skin texture and lighting of <Subject 2>'s neck and body",
        }
    if mode == "anime_2d":
        return {
            "is_override": "1",
            "bg_def_style": "layout and lighting",
            "bg_transform": "while completely restyling the entire environment, walls, furniture, floor, and lighting into vibrant 2D anime illustration background art with crisp clean anime linework, painted 2D textures, and smooth cel shading",
            "of_p1": "vibrant 2D anime illustration style with crisp clean anime linework, smooth cel shading, and cohesive 2D painted anime background art",
            "face_restyle": "completely redrawn in 2D anime illustration style with crisp anime linework, anime eyes, and smooth cel shading",
            "body_keep": "natural proportions",
            "costume_restyle": "completely redrawn in 2D anime illustration style with crisp anime linework and smooth cel shading",
            "fusion_overview": "with both the entire scene <Subject 1> and <Subject 2> completely unified in vibrant 2D anime illustration style with crisp anime linework, 2D painted anime background art, and smooth cel shading",
            "fusion_s1_keep": "2D painted anime background art, crisp linework, and cel-shaded colors",
            "fusion_s2_match": "completely rendered in 2D anime illustration style with crisp anime linework, smooth cel shading, matching scale, directional lighting, and 2D color palette",
            "fusion_p3_style": "completely rendered in vibrant 2D anime illustration style with crisp anime linework and smooth cel shading matching <Subject 1>'s 2D painted anime scene",
            "s4_s3_def": "The 2D anime illustration style, crisp anime linework, anime eye rendering, cel skin shading, and 2D hair texture of the character in <Picture 1> is <Subject 3>.",
            "s4_overview_verb": "completely redrawn in 2D anime style <Subject 3>",
            "s4_s1_restyle": "completely restyled into 2D anime style <Subject 3>",
            "s4_s3_apply": "completely redrawing <Subject 1>'s face, anime eyes, skin, and hair strictly in 2D anime illustration style with crisp anime linework and smooth cel shading matching <Picture 1>'s character",
            "s4_p3_match": "matches the exact 2D anime linework and cel shading of <Subject 2>'s neck and body",
        }
    # Default: match_source — 100% neutral (ZERO photography triggers AND ZERO anime/drawing/linework triggers!)
    return {
        "is_override": "",
        "bg_def_style": "original visual style",
        "bg_transform": "retaining the exact original visual style and surface texture of <Picture 1>",
        "of_p1": "exact original visual style and surface texture of <Picture 1>",
        "face_restyle": "matched strictly to <Picture 1>'s exact visual style, surface texture, and lighting",
        "body_keep": "original visual style and surface texture",
        "costume_restyle": "matched strictly to <Picture 1>'s exact visual style and surface texture",
        "fusion_overview": "matched strictly to the exact visual style, surface texture, and lighting of <Picture 1>",
        "fusion_s1_keep": "original visual style and surface texture",
        "fusion_s2_match": "strictly matching <Picture 1>'s exact visual style, surface texture, scale, directional lighting, and color tone",
        "fusion_p3_style": "matched strictly to the exact visual style, surface texture, and lighting of <Picture 1>",
        "s4_s3_def": "The visual style, surface texture, skin appearance, eye look, hair texture, and directional lighting of the character in <Picture 1> is <Subject 3>.",
        "s4_overview_verb": "completely matched to <Subject 3>",
        "s4_s1_restyle": "completely matched to <Subject 3>",
        "s4_s3_apply": "matching <Subject 1>'s face, eyes, skin, and hair strictly to the exact visual style, surface texture, color tone, and lighting of <Picture 1>'s character",
        "s4_p3_match": "matches the exact visual style, surface texture, and lighting of <Subject 2>'s neck and body",
    }


def _build_bg_clean_prompt(style_mode: str = "match_source") -> str:
    """Stage 1 (Decoupled): Remove the person from <Picture 1> to produce a 0-person empty background scene,
    and restyle the entire empty scene when style_mode is anime_2d or photorealistic."""
    st = _style_tokens(style_mode)
    if st["is_override"]:
        return (
            "The surrounding background environment, architecture, furniture, floor, lighting direction, and camera framing "
            "of <Picture 1> is <Subject 1>. "
            f"The target image shows only the completely empty, uninhabited <Subject 1> with the person in <Picture 1> completely removed, "
            f"rendered entirely in {st['of_p1']}. "
            f"<Subject 1> is partially preserved, retaining the exact spatial layout, furniture arrangement, floor plane, and perspective of <Picture 1> "
            f"{st['bg_transform']}, and seamlessly filling the vacated area with continuous matching walls, objects, and floor surface. "
            f"In the target image, <Subject 1> is a completely empty, quiet, uninhabited scene rendered from edge to edge in {st['of_p1']}."
        )
    return (
        "The surrounding background environment, architecture, furniture, floor, lighting, camera framing, "
        "and original visual style of <Picture 1> is <Subject 1>. "
        "The target image shows only the completely empty, uninhabited <Subject 1> with the person in <Picture 1> completely removed. "
        "<Subject 1> is partially preserved, retaining the exact setting, furniture, floor plane, lighting, perspective, and original visual style and surface texture of <Picture 1> "
        "while seamlessly filling the vacated area with continuous matching walls, objects, and floor surface. "
        "In the target image, <Subject 1> is a completely empty, quiet, uninhabited scene with clean uninterrupted floor and background surfaces."
    )


def _build_decoupled_person_prompt(
    has_portrait: bool,
    has_costume: bool,
    has_pose: bool,
    costume_meta: Optional[Dict[str, Any]] = None,
    pose_meta: Optional[Dict[str, Any]] = None,
    pose_mode: str = "depth",
    pose_prompt_override: str = "",
    style_mode: str = "match_source",
) -> str:
    """Stage 2 (Decoupled): Generate ONLY 1 solo person on a clean neutral studio backdrop.
    When all 3 (portrait + costume + pose) are selected, Stage 2 runs the proven 3-image
    (source_image + costume + pose) pipeline to lock original style, camera scale, and
    physics identical to Test #3, deferring the pure 2-image face swap to Stage 4."""
    effective_portrait = has_portrait and not (has_portrait and has_costume and has_pose)
    return _build_auto_prompt(
        has_portrait=effective_portrait,
        has_costume=has_costume,
        has_pose=has_pose,
        background_mode="clean_studio",
        costume_meta=costume_meta,
        pose_meta=pose_meta,
        pose_mode=pose_mode,
        pose_prompt_override=pose_prompt_override,
        style_mode=style_mode,
    )


def _build_stage4_face_prompt(style_mode: str = "match_source") -> str:
    """Stage 4 (Decoupled All-3): Pure 2-image face swap (<Picture 1>=physically grounded Stage 3 image,
    <Picture 2>=portrait), locking body/outfit/pose/scene as fully preserved while applying an explicit
    <Subject 3> visual-style attribute transfer controlled by style_mode."""
    st = _style_tokens(style_mode)
    return (
        "The facial features, identity, and hairstyle shape of the person in <Picture 2> is <Subject 1>. "
        "The body below the neck, clothing, body pose, grounded physical position, lighting, and background environment "
        "of <Picture 1> is <Subject 2>. "
        f"{st['s4_s3_def']} "
        f"The target image shows only one person — <Subject 1> {st['s4_overview_verb']}, "
        "replacing the original head and face of <Picture 1> onto <Subject 2>. "
        "<Subject 1> is partially preserved, keeping <Picture 2>'s recognizable facial features and hairstyle shape "
        f"while {st['s4_s1_restyle']} and rescaled strictly to match the small natural head size, "
        "head tilt, viewing angle, gaze, neck width, and directional lighting of <Picture 1>. "
        "<Subject 2> is fully preserved. "
        f"<Subject 3> is an attribute transfer applied directly to <Subject 1>, {st['s4_s3_apply']}. "
        f"In the target image, <Subject 1> is fully presented in <Subject 3> so the head seamlessly {st['s4_p3_match']}, "
        "fitting strictly inside the exact head dimensions and neck angle above <Subject 2> with <Subject 2>'s pose, outfit, grounded contact, and background completely unchanged."
    )


def _build_fusion_prompt(
    has_pose: bool,
    pose_meta: Optional[Dict[str, Any]] = None,
    pose_prompt_override: str = "",
    style_mode: str = "match_source",
) -> str:
    """Stage 3 (Decoupled): Physically ground the 1 solo person (<Picture 2>) into the 0-person empty scene (<Picture 1>),
    respecting style_mode (match_source / photorealistic / anime_2d)."""
    st = _style_tokens(style_mode)
    pose_desc = _describe_pose_en(pose_meta, override=pose_prompt_override) if has_pose else ""
    regime = _classify_pose_regime(pose_meta, pose_desc) if has_pose else "standing"
    is_duo = regime == "duo"
    ground = _grounding_clause(regime, "<Subject 2>", "<Subject 1>", for_fusion=True)
    if is_duo:
        subj2_def = "The characters in <Picture 2> are <Subject 2>."
        overview = (
            f"The target image shows <Subject 2> placed naturally into the empty scene <Subject 1>, "
            f"{st['fusion_overview']}."
        )
        p3_lead = (
            f"In the target image, <Subject 2> appears naturally inside <Subject 1>, keeping <Picture 2>'s exact pose and outfits "
            f"while {st['fusion_p3_style']}."
        )
    else:
        subj2_def = "The sole character in <Picture 2> is <Subject 2>."
        overview = (
            f"The target image shows only one person, <Subject 2>, placed naturally into the empty scene <Subject 1>, "
            f"{st['fusion_overview']}."
        )
        p3_lead = (
            f"In the target image, <Subject 2> is the sole person inside <Subject 1>, keeping <Picture 2>'s exact face, outfit, and pose "
            f"while {st['fusion_p3_style']}. "
            + ground
        )
    if st["is_override"]:
        s1_rel = (
            f"<Subject 1> is partially preserved, retaining the exact empty environment layout, architecture, furniture, floor plane, and perspective of <Picture 1> "
            f"{st['bg_transform']} and receiving realistic contact shadows and natural occlusion beneath <Subject 2>."
        )
    else:
        s1_rel = (
            f"<Subject 1> is partially preserved, retaining the exact empty environment, architecture, furniture, floor plane, lighting, perspective, "
            f"and {st['fusion_s1_keep']} of <Picture 1> while receiving realistic contact shadows and natural occlusion beneath <Subject 2>."
        )
    return (
        f"The empty background scene, floor plane, lighting, perspective, and {st['bg_def_style']} of <Picture 1> is <Subject 1>. "
        f"{subj2_def} "
        f"{overview} "
        f"{s1_rel} "
        f"<Subject 2> is partially preserved, retaining the exact face, hairstyle, slender body proportions, natural bust proportions, clothing, "
        f"and exact body pose of <Picture 2> while {st['fusion_s2_match']}. "
        f"{p3_lead}"
    )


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
    style_mode: str = "match_source",
) -> str:
    """Build a concise native MiniMax-H3-Image <Picture N> / <Subject N> 3-part prompt.
    Enforces single-person identity lock (assuming 1-person source photo), pose-aware
    physical grounding in keep_scene mode, and CFG=1.0-safe style_mode control."""
    st = _style_tokens(style_mode)
    keep_scene = background_mode != "clean_studio"
    pose_desc = _describe_pose_en(pose_meta, override=pose_prompt_override) if has_pose else ""
    costume_desc = _describe_costume_en(costume_meta) if has_costume else ""
    regime = _classify_pose_regime(pose_meta, pose_desc) if has_pose else "none"
    is_duo = regime == "duo"

    # Case 0: Nothing selected from PoseAtlas
    if not (has_portrait or has_costume or has_pose):
        if keep_scene:
            if st["is_override"]:
                return (
                    "The sole character and surrounding scene in <Picture 1> is <Subject 1>. "
                    f"The target image shows <Subject 1> completely transformed from edge to edge into {st['of_p1']}. "
                    f"<Subject 1> is partially preserved, retaining the exact identity, pose, clothing, and scene layout of <Picture 1> "
                    f"{st['bg_transform']} and rendering the character in {st['of_p1']}. "
                    f"In the target image, both the sole character and the entire background scene are completely rendered in {st['of_p1']}."
                )
            return (
                "The sole character and scene in <Picture 1> is <Subject 1>. "
                "The target image faithfully preserves <Subject 1>. "
                "<Subject 1> is fully preserved."
            )
        if st["is_override"]:
            return (
                "The sole character in <Picture 1> is <Subject 1>. "
                f"The target image isolates only one person, <Subject 1>, against a clean neutral backdrop, "
                f"with the background of <Picture 1> removed, completely transformed into {st['of_p1']}. "
                f"<Subject 1> is partially preserved, retaining identity, pose, and clothing while rendered entirely in {st['of_p1']}. "
                f"In the target image, only <Subject 1> appears on a clean neutral backdrop in {st['of_p1']}."
            )
        return (
            "The sole character in <Picture 1> is <Subject 1>. "
            "The target image isolates only one person, <Subject 1>, against a clean neutral backdrop, "
            "with the background of <Picture 1> removed. "
            "<Subject 1> is fully preserved. "
            f"In the target image, only <Subject 1> appears on a clean neutral backdrop in the {st['of_p1']}."
        )

    # Case A-All3: Portrait + Costume + Pose ALL selected ->
    # The original person in <Picture 1> is wholly replaced (face, outfit, AND pose all change).
    if has_portrait and has_costume and has_pose:
        defs = [
            "The person in <Picture 2> is <Subject 1>.",
            "The complete outfit in <Picture 3> is <Subject 2>.",
            "The body posture of the figure in <Picture 4> is <Subject 3>.",
        ]
        bg_subj = None
        if keep_scene:
            bg_subj = "<Subject 4>"
            defs.append(f"The surrounding background environment and {st['bg_def_style']} of <Picture 1> is <Subject 4>.")

        if keep_scene:
            if is_duo:
                overview = (
                    "The target image shows <Subject 1> replacing the person from <Picture 1>, "
                    f"wearing <Subject 2> and adopting <Subject 3> inside <Subject 4>, in the {st['of_p1']}."
                )
            else:
                overview = (
                    "The target image shows only one person, <Subject 1>, replacing the person from <Picture 1>, "
                    f"wearing <Subject 2> and adopting <Subject 3> inside <Subject 4>, in the {st['of_p1']}."
                )
        else:
            solo_prefix = "only one person, <Subject 1>," if not is_duo else "<Subject 1>"
            overview = (
                f"The target image shows {solo_prefix} wearing <Subject 2> and adopting <Subject 3> against a clean neutral backdrop, "
                f"with the background of <Picture 1> removed, in the {st['of_p1']}."
            )

        rels = [
            f"<Subject 1> is partially preserved, retaining <Picture 2>'s exact face, identity, and hairstyle with a slender body frame, natural bust proportions, natural head-to-shoulder ratio, and {st['face_restyle']}.",
            f"<Subject 2> is an attribute transfer applied solely to <Subject 1>, refitted onto <Subject 1>'s slender frame and {st['costume_restyle']}.",
            "<Subject 3> is an attribute transfer applied solely to <Subject 1>, transferring only the torso, arm, and leg posture of <Picture 4>.",
        ]
        if bg_subj:
            if st["is_override"]:
                rels.append(
                    f"<Subject 4> is partially preserved, keeping <Picture 1>'s spatial layout and perspective {st['bg_transform']}, "
                    "seamlessly filling the vacated spot where the person stood in <Picture 1> and supporting <Subject 1>'s new pose with contact shadows."
                )
            else:
                rels.append(
                    "<Subject 4> is partially preserved, keeping <Picture 1>'s environment, lighting, perspective, and original visual style and surface texture "
                    "while seamlessly filling the vacated spot where the person stood in <Picture 1> and supporting <Subject 1>'s new pose with contact shadows."
                )

        p3 = []
        p_det = f": {pose_desc}" if pose_desc else ""
        if keep_scene and not is_duo:
            p3.append(
                f"In the target image, <Subject 1> is the sole person in <Subject 4>, adopting <Picture 4>'s exact posture{p_det}."
            )
            p3.append(_grounding_clause(regime, "<Subject 1>", "<Subject 4>"))
        else:
            p3.append(f"In the target image, <Subject 1> adopts <Picture 4>'s exact posture{p_det}.")
        if costume_desc:
            p3.append(
                f"<Subject 1> wears the complete outfit from <Picture 3> ({costume_desc}) in the {st['of_p1']}."
            )
        return " ".join(defs + [overview] + rels + p3)

    # Case A: Portrait/face swap enabled (without all 3 simultaneously) -> promote <Picture 2> face to <Subject 1>
    if has_portrait:
        cloth_keep = "" if has_costume else ", exact clothing and accessories"
        pose_keep = "" if has_pose else ", body pose"
        defs = [
            "The face, identity, and hairstyle of the person in <Picture 2> is <Subject 1>.",
            f"The body below the neck, slender proportions, natural bust proportions{cloth_keep}{pose_keep}, and {st['body_keep']} of the sole character in <Picture 1> is <Subject 2>.",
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
            defs.append(f"The body posture of the figure in {z_pic} is {z_subj}.")
            pic_idx += 1
            subj_idx += 1
        if keep_scene:
            bg_subj = f"<Subject {subj_idx}>"
            defs.append(f"The surrounding background environment of <Picture 1> is {bg_subj}.")

        extras = []
        if c_subj:
            extras.append(f"wearing {c_subj}")
        if z_subj:
            extras.append(f"adopting {z_subj}")
        extra_str = f", {' and '.join(extras)}" if extras else ""

        if keep_scene:
            if is_duo:
                overview = (
                    f"The target image shows the original head and face of <Picture 1> completely replaced by <Subject 1> "
                    f"onto <Subject 2>{extra_str}, inside {bg_subj}, in the {st['of_p1']}."
                )
            else:
                overview = (
                    f"The target image shows only one person — <Subject 1> completely replacing the original head and face of <Picture 1> "
                    f"onto <Subject 2>{extra_str} — inside {bg_subj}, in the {st['of_p1']}."
                )
        else:
            solo_head = "only one person — " if not is_duo else ""
            solo_tail = " —" if not is_duo else ""
            overview = (
                f"The target image shows {solo_head}<Subject 1> completely replacing the original head and face of <Picture 1> "
                f"onto <Subject 2>{extra_str}{solo_tail} against a clean neutral backdrop with the background of <Picture 1> removed, "
                f"in the {st['of_p1']}."
            )

        rels = [
            f"<Subject 1> is partially preserved, retaining <Picture 2>'s exact face and hairstyle rescaled to <Picture 1>'s small head size and neck width, and {st['face_restyle']}.",
        ]
        if not has_costume and not has_pose:
            if st["is_override"]:
                rels.append(
                    f"<Subject 2> is partially preserved, retaining exact clothing, body pose, slender proportions, and natural bust proportions while completely rendered in {st['of_p1']}."
                )
            else:
                rels.append("<Subject 2> is fully preserved.")
        else:
            ch = [x for x in ("clothing" if c_subj else "", "the entire body pose" if z_subj else "") if x]
            keep_c = "" if c_subj else "exact clothing, "
            style_ch = f" and completely rendered in {st['of_p1']}" if st["is_override"] else ""
            rels.append(
                f"<Subject 2> is partially preserved, retaining {keep_c}slender proportions, natural bust proportions, and {st['body_keep']} while completely changing {' and '.join(ch)}{style_ch}."
            )
        if c_subj:
            rels.append(
                f"{c_subj} is an attribute transfer applied solely to <Subject 2>, refitted onto <Subject 2>'s slender frame and {st['costume_restyle']}."
            )
        if z_subj:
            rels.append(
                f"{z_subj} is an attribute transfer applied solely to <Subject 2>, transferring only the torso, arm, and leg posture of {z_pic}."
            )
        if bg_subj:
            if st["is_override"]:
                pose_fill = " while seamlessly filling the vacated spot behind <Subject 2> and supporting <Subject 2>'s new pose with contact shadows" if has_pose else ""
                rels.append(
                    f"{bg_subj} is partially preserved, keeping <Picture 1>'s spatial layout, objects, and perspective {st['bg_transform']}{pose_fill}."
                )
            elif has_pose:
                rels.append(
                    f"{bg_subj} is partially preserved, keeping <Picture 1>'s environment, lighting, perspective, and original visual style and surface texture while seamlessly filling the vacated spot behind <Subject 2> and supporting <Subject 2>'s new pose with contact shadows."
                )
            else:
                rels.append(f"{bg_subj} is fully preserved.")

        p3 = []
        if z_subj:
            p_det = f": {pose_desc}" if pose_desc else ""
            if keep_scene and not is_duo:
                p3.append(
                    f"In the target image, this single character (<Subject 1> on <Subject 2>) is the sole person in {bg_subj}, "
                    f"leaving <Picture 1>'s previous stance to adopt {z_pic}'s exact posture{p_det}."
                )
                p3.append(_grounding_clause(regime, "The character", bg_subj))
            else:
                p3.append(
                    f"In the target image, the character moves out of <Picture 1>'s previous stance into {z_pic}'s exact posture{p_det}."
                )
        else:
            p3.append("In the target image, <Subject 1> fits strictly inside the original head size and neck width above <Subject 2>.")
            if keep_scene:
                p3.append(
                    f"This single character remains the sole person in {bg_subj}, keeping <Picture 1>'s grounded stance and scale."
                )
        if c_subj and costume_desc:
            p3.append(f"The character wears the complete outfit from {c_pic} ({costume_desc}) in the {st['of_p1']}.")
        elif not c_subj and z_subj:
            p3.append("The character remains fully dressed in the exact same clothing from <Picture 1>, naturally folding to fit the new pose.")
        if not keep_scene and not z_subj:
            p3.append(f"Only this single character appears on a clean neutral backdrop in the {st['of_p1']}.")
        return " ".join(defs + [overview] + rels + p3)

    # Case B: Portrait is NOT replaced -> preserve <Picture 1>'s character identity as <Subject 1>
    defs = ["The sole character in <Picture 1> is <Subject 1>."]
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
        defs.append(f"The body posture of the figure in {z_pic} is {z_subj}.")
        pic_idx += 1
        subj_idx += 1
    if keep_scene:
        bg_subj = f"<Subject {subj_idx}>"
        defs.append(f"The surrounding background environment of <Picture 1> is {bg_subj}.")

    actions = []
    if c_subj:
        actions.append(f"wearing {c_subj}")
    if z_subj:
        actions.append(f"adopting {z_subj}")

    if keep_scene:
        if is_duo:
            overview = (
                f"The target image shows <Subject 1> {' and '.join(actions)} inside {bg_subj}, "
                f"keeping the {st['of_p1']}."
            )
        else:
            overview = (
                f"The target image shows only one person, <Subject 1>, {' and '.join(actions)} inside {bg_subj}, "
                f"keeping the {st['of_p1']}."
            )
    else:
        solo_prefix = "only one person, <Subject 1>," if not is_duo else "<Subject 1>"
        overview = (
            f"The target image shows {solo_prefix} {' and '.join(actions)} against a clean neutral backdrop, "
            f"with the background of <Picture 1> removed, keeping the {st['of_p1']}."
        )

    kept = ["exact face", "hair", "slender body proportions", "natural bust proportions", st["body_keep"]]
    changed = []
    if not c_subj:
        kept.append("exact clothing and accessories")
    else:
        changed.append("clothing")
    if not z_subj:
        kept.append("original body pose")
    else:
        changed.append("the entire body pose")

    style_ch_b = f" and completely rendered in {st['of_p1']}" if st["is_override"] else ""
    rels = [
        f"<Subject 1> is partially preserved, retaining {', '.join(kept)} while completely changing {' and '.join(changed)}{style_ch_b}.",
    ]
    if c_subj:
        rels.append(
            f"{c_subj} is an attribute transfer applied solely to <Subject 1>, refitted onto <Subject 1>'s slender frame and {st['costume_restyle']}."
        )
    if z_subj:
        rels.append(
            f"{z_subj} is an attribute transfer applied solely to <Subject 1>, transferring only the torso, arm, and leg posture of {z_pic}."
        )
    if bg_subj:
        if st["is_override"]:
            pose_fill = " while seamlessly filling the vacated spot behind <Subject 1> and supporting <Subject 1>'s new pose with contact shadows" if has_pose else ""
            rels.append(
                f"{bg_subj} is partially preserved, keeping <Picture 1>'s spatial layout, objects, and perspective {st['bg_transform']}{pose_fill}."
            )
        elif has_pose:
            rels.append(
                f"{bg_subj} is partially preserved, keeping <Picture 1>'s environment, lighting, perspective, and original visual style and surface texture while seamlessly filling the vacated spot behind <Subject 1> and supporting <Subject 1>'s new pose with contact shadows."
            )
        else:
            rels.append(f"{bg_subj} is fully preserved.")

    p3 = []
    if z_subj:
        p_det = f": {pose_desc}" if pose_desc else ""
        if keep_scene and not is_duo:
            p3.append(
                f"In the target image, <Subject 1> is the sole person in {bg_subj}, leaving <Picture 1>'s previous stance "
                f"to adopt {z_pic}'s exact posture{p_det}."
            )
            p3.append(_grounding_clause(regime, "<Subject 1>", bg_subj))
        else:
            p3.append(
                f"In the target image, <Subject 1> moves out of <Picture 1>'s previous stance into {z_pic}'s exact posture{p_det}."
            )
    elif keep_scene:
        p3.append(
            f"In the target image, <Subject 1> remains the sole person in {bg_subj}, keeping <Picture 1>'s grounded stance, body scale, and camera distance."
        )
    if c_subj and costume_desc:
        p3.append(f"<Subject 1> wears the complete outfit from {c_pic} ({costume_desc}) in the {st['of_p1']}.")
    elif not c_subj and z_subj:
        p3.append("<Subject 1> remains fully dressed in the exact same clothing from <Picture 1>, naturally folding to fit the new pose.")
    if not keep_scene and not z_subj:
        p3.append(f"Only <Subject 1> appears on a clean neutral backdrop in the {st['of_p1']}.")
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
        "BOOLEAN",
        "STRING",
        "STRING",
        "STRING",
        "IMAGE",
        "IMAGE",
        "IMAGE",
        "IMAGE",
        "BOOLEAN",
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
        "use_decoupled",
        "bg_clean_prompt",
        "person_prompt",
        "fusion_prompt",
        "person_img_1",
        "person_img_2",
        "person_img_3",
        "person_img_4",
        "use_stage4_faceswap",
        "stage4_face_prompt",
        "portrait_aligned",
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
                "decouple_mode": (
                    ["auto", "always", "off"],
                    {
                        "default": "auto",
                        "tooltip": "背景与人物解耦融合模式：auto=保留场景且换姿势时自动启用解耦(防双人+优化物理落地)；always=keep_scene始终解耦；off=单步直出",
                    },
                ),
                "style_mode": (
                    ["match_source", "photorealistic", "anime_2d"],
                    {
                        "default": "match_source",
                        "tooltip": "画风锁定模式：match_source=完全中性跟随原图风格；photorealistic=强锁真实摄影皮肤/光影质感；anime_2d=强锁2D动漫线条/赛璐璐质感",
                    },
                ),
                "source_image": ("IMAGE",),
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
        decouple_mode="auto",
        style_mode="match_source",
        source_image=None,
    ):
        src_sig = ""
        if source_image is not None:
            try:
                src_sig = f"|{tuple(source_image.shape)}:{float(source_image.mean()):.5f}"
            except Exception:
                src_sig = "|img"
        return f"{quality}|{portrait_id}|{costume_id}|{pose_id}|{pose_mode}|{background_mode}|{pose_prompt_override}|{decouple_mode}|{style_mode}{src_sig}"

    def load_combo(
        self,
        quality: str = "full",
        portrait_id: str = "",
        costume_id: str = "",
        pose_id: str = "",
        pose_mode: str = "depth",
        background_mode: str = "keep_scene",
        pose_prompt_override: str = "",
        decouple_mode: str = "auto",
        style_mode: str = "match_source",
        source_image: Optional[torch.Tensor] = None,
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
        has_any = has_portrait or has_costume or has_pose
        pose_name = ""
        if z_meta:
            pose_name = f"{z_meta.get('zh', '')}（{z_meta.get('category', '')}・{z_meta.get('angle_zh', '')}）"

        # Pack active PoseAtlas references sequentially into <Picture 2>, <Picture 3>, <Picture 4>
        # while <Picture 1> ALWAYS remains the user's uploaded base image (LoadImage):
        packed: list[torch.Tensor] = []
        p_aligned = _align_multiple(p_img, 32, max_side=1024) if has_portrait else None
        c_aligned = _align_multiple(c_img, 32) if has_costume else None
        z_aligned = _align_multiple(z_img, 32) if has_pose else None
        if p_aligned is not None:
            packed.append(p_aligned)
        if c_aligned is not None:
            packed.append(c_aligned)
        if z_aligned is not None:
            packed.append(z_aligned)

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
            style_mode=style_mode,
        )

        # Decoupled 3-stage pipeline routing (Stage 1: Clean BG -> Stage 2: Clean Solo Person -> Stage 3: 2-Image Fusion)
        keep_scene = background_mode != "clean_studio"
        use_decoupled = bool(
            keep_scene
            and has_any
            and (decouple_mode == "always" or (decouple_mode == "auto" and has_pose))
        )
        bg_clean_prompt = _build_bg_clean_prompt(style_mode=style_mode)
        person_prompt = _build_decoupled_person_prompt(
            has_portrait=has_portrait,
            has_costume=has_costume,
            has_pose=has_pose,
            costume_meta=c_meta,
            pose_meta=z_meta,
            pose_mode=pose_mode,
            pose_prompt_override=pose_prompt_override,
            style_mode=style_mode,
        )
        fusion_prompt = _build_fusion_prompt(
            has_pose=has_pose,
            pose_meta=z_meta,
            pose_prompt_override=pose_prompt_override,
            style_mode=style_mode,
        )

        # Stage 2 image packing:
        # When all 3 (portrait + costume + pose) are selected in decoupled mode, run the exact proven 3-image
        # (source_image + costume + pose) pipeline through Stage 2 & Stage 3 so camera scale, style, and
        # physical grounding match Test #3 identically, then run pure 2-image face swap in Stage 4!
        is_all3 = bool(has_portrait and has_costume and has_pose)
        use_stage4_faceswap = bool(use_decoupled and is_all3)
        stage4_face_prompt = _build_stage4_face_prompt(style_mode=style_mode)
        if is_all3:
            person_img_1 = source_image
            person_img_2 = c_aligned
            person_img_3 = z_aligned
            person_img_4 = None
        else:
            person_img_1 = source_image
            person_img_2 = ref_image_2
            person_img_3 = ref_image_3
            person_img_4 = ref_image_4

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
            use_decoupled,
            bg_clean_prompt,
            person_prompt,
            fusion_prompt,
            person_img_1,
            person_img_2,
            person_img_3,
            person_img_4,
            use_stage4_faceswap,
            stage4_face_prompt,
            p_aligned,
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
