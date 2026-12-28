"""Automated verification tests for ComfyUI-PoseAtlas-Browser."""

import importlib.util
import json
import os
import shutil
import sys
import tempfile
import types

from PIL import Image

PLUGIN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRATCH_DATA_DIR = r"C:\Users\Rui\.gemini\antigravity\brain\2d6d4027-6df5-4992-afe6-ca6340521b94\scratch"


def load_plugin_package():
    pkg_name = "comfyui_poseatlas_browser_testpkg"
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        os.path.join(PLUGIN_DIR, "__init__.py"),
        submodule_search_locations=[PLUGIN_DIR],
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    pkg = load_plugin_package()
    assert "PoseAtlasComboBrowser" in pkg.NODE_CLASS_MAPPINGS
    assert "PoseAtlasSingleBrowser" in pkg.NODE_CLASS_MAPPINGS
    assert pkg.WEB_DIRECTORY == "./web"

    atlas_store = sys.modules["comfyui_poseatlas_browser_testpkg.atlas_store"]
    nodes_mod = sys.modules["comfyui_poseatlas_browser_testpkg.nodes"]

    with tempfile.TemporaryDirectory() as tmp:
        data_dir = os.path.join(tmp, "data")
        img_dir = os.path.join(tmp, "images")
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(img_dir, exist_ok=True)

        # Seed real upstream JSON schemas downloaded earlier
        shutil.copy(os.path.join(SCRATCH_DATA_DIR, "poses_data.json"), os.path.join(data_dir, "poses.json"))
        shutil.copy(os.path.join(SCRATCH_DATA_DIR, "costumes_data.json"), os.path.join(data_dir, "costumes.json"))
        shutil.copy(os.path.join(SCRATCH_DATA_DIR, "faces_data.json"), os.path.join(data_dir, "faces.json"))

        store = atlas_store.AtlasStore(cache_dir=tmp)
        atlas_store._STORE_SINGLETON = store

        cat = store.get_catalog()
        assert cat["totals"]["costume"] == 1407, cat["totals"]
        assert cat["totals"]["pose"] == 1439, cat["totals"]
        assert cat["totals"]["pose_groups"] == 288, cat["totals"]
        assert cat["totals"]["portrait"] == 1499, cat["totals"]
        assert cat["totals"]["all"] == 4345, cat["totals"]

        # Verify trilingual search indexing on costumes
        c0 = store.resolve_item("costume", "SPR-0001")
        assert c0 is not None
        assert "针织" in c0["search"] and "knit" in c0["search"] and "ニット" in c0["search"]

        # Verify pose lookup by variant ID and group ID fallback
        p_var = store.resolve_item("pose", "full_sexy_P001:front")
        p_grp = store.resolve_item("pose", "full_sexy_P001")
        assert p_var is not None and p_grp is not None
        assert p_var["id"] == "full_sexy_P001:front"

        # Verify portrait full_remote priority
        f0 = store.resolve_item("portrait", "f71f980dde3")
        assert f0 is not None
        _, f_urls = store._candidate_urls(f0, "full")
        assert f_urls[0].startswith("https://ai-portrait-gallery.pages.dev/img/full/")

        # Seed dummy cached image files (including depth map!) to test full tensor loading without network
        depth_rel = f"depth/img/{os.path.splitext(os.path.basename(p_var['full']))[0]}.png"
        for rel, size, mode in [
            (c0["full"], (128, 192), "RGB"),
            (p_var["full"], (96, 128), "RGBA"),
            (depth_rel, (96, 128), "RGBA"),
            (f0["full"], (112, 140), "RGB"),
        ]:
            full_path = os.path.join(img_dir, rel.replace("/", os.sep))
            os.makedirs(os.path.dirname(full_path), exist_ok=True)
            img = Image.new(mode, size, (200, 100, 50, 128) if mode == "RGBA" else (200, 100, 50))
            img.save(full_path)

        # Test PoseAtlasComboBrowser across ALL 8 (has_portrait, has_costume, has_pose) combinations!
        combo = nodes_mod.PoseAtlasComboBrowser()

        # 1) All 3 selected: ref2=portrait, ref3=costume, ref4=pose
        res = combo.load_combo(
            quality="full",
            portrait_id="f71f980dde3",
            costume_id="SPR-0001",
            pose_id="full_sexy_P001:front",
        )
        (
            p_img, c_img, z_img, p_mask, c_mask, z_mask,
            info_str, c_tags, has_pose, pose_name, has_portrait, has_costume,
            ref2, ref3, auto_p, ref4,
            use_decoupled, bg_clean_p, person_p, fusion_p,
            p_img1, p_img2, p_img3, p_img4, use_s4, s4_prompt, p_aligned_out,
        ) = res
        assert use_decoupled is True
        assert use_s4 is True
        assert "completely empty, uninhabited" in bg_clean_p
        # All-3 decoupled Stage 2 runs the exact proven (source_image + costume + pose) 3-image pipeline, deferring face swap to Stage 4!
        assert "The sole character in <Picture 1> is <Subject 1>." in person_p
        assert "<Picture 4>" not in person_p
        assert "The empty background scene" in fusion_p and "only one person, <Subject 2>" in fusion_p
        assert "surface texture" in fusion_p
        assert "<Subject 2> is fully preserved." in s4_prompt and "head tilt, viewing angle" in s4_prompt
        assert "<Subject 3> is an attribute transfer applied directly to <Subject 1>" in s4_prompt
        assert "completely matched to <Subject 3>" in s4_prompt
        # Verify style_mode strict isolation:
        # 1) match_source must contain ZERO anime/drawing triggers AND ZERO photo triggers!
        for prm_chk in (auto_p, bg_clean_p, person_p, fusion_p, s4_prompt):
            low = prm_chk.lower()
            for bad in ("linework", "shading", "redrawn", "artistic", "art style", "anime", "illustration", "cel ", "photograph", "dslr", "photorealistic"):
                assert bad not in low, f"match_source leaked style trigger '{bad}' in: {prm_chk}"
        # 2) photorealistic must include photographic cues and ZERO anime/drawing triggers!
        r_photo = combo.load_combo(quality="full", portrait_id="f71f980dde3", costume_id="SPR-0001", pose_id="full_sexy_P001:front", style_mode="photorealistic")
        for idx in (14, 17, 18, 19, 25):
            low = r_photo[idx].lower()
            assert "photographic" in low or "photograph" in low, f"photorealistic missing photo cue in slot {idx}: {r_photo[idx]}"
            for bad in ("linework", "shading", "redrawn", "anime", "cel ", "illustration", "art style"):
                assert bad not in low, f"photorealistic leaked anime trigger '{bad}' in slot {idx}: {r_photo[idx]}"
        # 3) anime_2d must include 2D anime cues for BOTH character AND background scene, and ZERO photo triggers!
        r_anime = combo.load_combo(quality="full", portrait_id="f71f980dde3", costume_id="SPR-0001", pose_id="full_sexy_P001:front", style_mode="anime_2d")
        for idx in (14, 17, 18, 19, 25):
            low = r_anime[idx].lower()
            assert "2d anime" in low, f"anime_2d missing 2D anime cue in slot {idx}: {r_anime[idx]}"
            for bad in ("photograph", "dslr", "photorealistic"):
                assert bad not in low, f"anime_2d leaked photo trigger '{bad}' in slot {idx}: {r_anime[idx]}"
        # Specifically verify anime_2d restyles background scene even when has_pose=False (must NOT say bg is fully preserved!)
        assert "completely restyling the entire environment" in r_anime[17].lower()
        assert "completely restyling the entire environment" in r_anime[19].lower()
        r_anime_nopose = combo.load_combo(quality="full", portrait_id="f71f980dde3", costume_id="SPR-0001", pose_id="", style_mode="anime_2d")
        assert "<Subject 4> is fully preserved." not in r_anime_nopose[14]
        assert "completely restyling the entire environment" in r_anime_nopose[14].lower()
        r_anime_empty = combo.load_combo(quality="full", portrait_id="", costume_id="", pose_id="", style_mode="anime_2d")
        assert "<Subject 1> is fully preserved." not in r_anime_empty[14]
        assert "2d anime" in r_anime_empty[14].lower()
        assert p_img1 is None and tuple(p_img2.shape) == (1, 192, 128, 3) and tuple(p_img3.shape) == (1, 128, 96, 3) and p_img4 is None
        assert p_aligned_out is not None and p_aligned_out.shape[1] % 32 == 0

        # Verify decouple_mode routing across auto / always / off & clean_studio
        import torch
        dummy_src = torch.zeros((1, 160, 128, 3), dtype=torch.float32)
        r_all3_src = combo.load_combo(quality="full", portrait_id="f71f980dde3", costume_id="SPR-0001", pose_id="full_sexy_P001:front", decouple_mode="auto", source_image=dummy_src)
        assert r_all3_src[16] is True and r_all3_src[24] is True and r_all3_src[20] is dummy_src and tuple(r_all3_src[21].shape) == (1, 192, 128, 3) and tuple(r_all3_src[22].shape) == (1, 128, 96, 3) and r_all3_src[23] is None
        r_cp = combo.load_combo(quality="full", portrait_id="", costume_id="SPR-0001", pose_id="full_sexy_P001:front", decouple_mode="auto", source_image=dummy_src)
        assert r_cp[16] is True and r_cp[24] is False and r_cp[20] is dummy_src and tuple(r_cp[21].shape) == (1, 192, 128, 3) and tuple(r_cp[22].shape) == (1, 128, 96, 3) and r_cp[23] is None
        r_no_pose = combo.load_combo(quality="full", portrait_id="f71f980dde3", costume_id="SPR-0001", pose_id="", decouple_mode="auto", source_image=dummy_src)
        assert r_no_pose[16] is False
        r_always = combo.load_combo(quality="full", portrait_id="f71f980dde3", costume_id="SPR-0001", pose_id="", decouple_mode="always", source_image=dummy_src)
        assert r_always[16] is True
        r_studio = combo.load_combo(quality="full", portrait_id="f71f980dde3", costume_id="SPR-0001", pose_id="full_sexy_P001:front", background_mode="clean_studio", decouple_mode="always", source_image=dummy_src)
        assert r_studio[16] is False
        r_off = combo.load_combo(quality="full", portrait_id="f71f980dde3", costume_id="SPR-0001", pose_id="full_sexy_P001:front", decouple_mode="off", source_image=dummy_src)
        assert r_off[16] is False
        # Verify Stage 3 fusion prompt has ZERO CFG=1.0 trigger words across all 6 pose regimes
        for pid, expected_phrase in [
            ("full_sexy_P001:front", "feet planted firmly"),
            ("full_single_P061:front", "squats lowered to floor level"),
            ("full_sexy_P031:front", "kneels lowered directly onto"),
            ("full_sexy_P016:front", "sits lowered directly onto"),
            ("full_sexy_P046:front", "rests lowered flat onto"),
            ("upper80v2_P001:front", "placed naturally in the foreground"),
        ]:
            fp = nodes_mod._build_fusion_prompt(True, store.resolve_item("pose", pid))
            fpl = fp.lower()
            assert expected_phrase in fpl, f"Fusion missing '{expected_phrase}' for {pid}: {fp}"
            for bad in ("floating", "hovering", "second person", "duplicate", "two people", "other people", "line-art", "mannequin", "sketch"):
                assert bad not in fpl, f"Forbidden trigger '{bad}' in fusion prompt for {pid}"
        assert tuple(p_img.shape) == (1, 140, 112, 3)
        assert tuple(c_img.shape) == (1, 192, 128, 3)
        assert tuple(z_img.shape) == (1, 128, 96, 3)
        assert tuple(z_mask.shape) == (1, 128, 96)
        assert 0.45 < float(z_mask.mean()) < 0.55
        assert has_pose is True and has_portrait is True and has_costume is True
        assert ref2.shape[1] % 32 == 0 and ref2.shape[2] % 32 == 0
        assert tuple(ref3.shape) == (1, 192, 128, 3)
        assert tuple(ref4.shape) == (1, 128, 96, 3)
        assert all(tag in auto_p for tag in ("<Picture 1>", "<Picture 2>", "<Picture 3>", "<Picture 4>"))
        assert "正面" in pose_name
        info = json.loads(info_str)
        assert info["costume"]["id"] == "SPR-0001"
        assert info["pose"]["id"] == "full_sexy_P001:front"
        assert info["portrait"]["id"] == "f71f980dde3"
        assert "针织" in c_tags and "knit" in c_tags

        # 2) Portrait ONLY (face swap onto <Picture 1>!): ref2=portrait, ref3=None, ref4=None
        res_face_only = combo.load_combo(quality="full", portrait_id="f71f980dde3", costume_id="", pose_id="")
        assert res_face_only[10] is True and res_face_only[11] is False and res_face_only[8] is False
        assert res_face_only[12] is not None and res_face_only[13] is None and res_face_only[15] is None
        assert "<Picture 1>" in res_face_only[14] and "<Picture 2>" in res_face_only[14]
        assert "<Picture 3>" not in res_face_only[14]
        assert "in <Picture 2> is <Subject 1>" in res_face_only[14]
        assert "body below the neck" in res_face_only[14]
        assert "completely replacing the original head and face" in res_face_only[14]
        assert "only one person" in res_face_only[14]
        assert "exact clothing" in res_face_only[14]

        # 3) Pose ONLY -> explicitly preserves <Picture 1>'s existing clothing while changing only posture!
        res_pose_only = combo.load_combo(quality="full", portrait_id="", costume_id="", pose_id="full_sexy_P001:front")
        assert res_pose_only[11] is False and res_pose_only[8] is True and res_pose_only[10] is False
        assert tuple(res_pose_only[12].shape) == (1, 128, 96, 3)
        assert res_pose_only[13] is None and res_pose_only[15] is None
        assert "<Picture 1>" in res_pose_only[14] and "<Picture 2>" in res_pose_only[14]
        assert "<Picture 3>" not in res_pose_only[14]
        assert "exact same clothing" in res_pose_only[14]
        assert "only one person" in res_pose_only[14]
        assert "<Subject 3> is partially preserved" in res_pose_only[14]

        # 4) Costume ONLY
        res_costume_only = combo.load_combo(quality="full", portrait_id="", costume_id="SPR-0001", pose_id="")
        assert res_costume_only[11] is True and res_costume_only[8] is False and res_costume_only[10] is False
        assert tuple(res_costume_only[12].shape) == (1, 192, 128, 3)
        assert res_costume_only[13] is None and res_costume_only[15] is None
        assert "<Picture 2>" in res_costume_only[14] and "<Picture 3>" not in res_costume_only[14]

        # 5) Empty selection -> all refs None, <Subject 1> fully preserved
        res_empty = combo.load_combo(quality="full", portrait_id="", costume_id="", pose_id="")
        assert tuple(res_empty[0].shape) == (1, 1, 1, 3)
        assert res_empty[12] is None and res_empty[13] is None and res_empty[15] is None
        assert "<Picture 1>" in res_empty[14] and "<Subject 1> is fully preserved" in res_empty[14]
        assert "<Picture 2>" not in res_empty[14]

        # Verify ALL 16 combinations (2 background_modes x 8 portrait/costume/pose states)
        for bg_mode in ("keep_scene", "clean_studio"):
            for p_id in ("", "f71f980dde3"):
                for c_id in ("", "SPR-0001"):
                    for z_id in ("", "full_sexy_P001:front"):
                        r = combo.load_combo(
                            quality="full",
                            portrait_id=p_id,
                            costume_id=c_id,
                            pose_id=z_id,
                            background_mode=bg_mode,
                        )
                        prm = r[14]
                        prm_low = prm.lower()
                        for bad in (
                            "line-art", "mannequin", "sketch", "gray", "grey",
                            "dslr", "real-life photograph", "photography", "photorealistic",
                            "linework", "shading", "redrawn", "artistic", "art style", "anime", "illustration",
                            "floating", "hovering", "second person", "duplicate", "two people", "other people",
                        ):
                            assert bad not in prm_low, f"Forbidden trigger '{bad}' in ({bg_mode},{p_id},{c_id},{z_id})"
                        slots_n = bool(p_id) + bool(c_id) + bool(z_id)
                        max_words = 260 if slots_n <= 1 else (330 if slots_n == 2 else 370)
                        assert len(prm.split()) <= max_words, f"Prompt too bloated ({len(prm.split())} words): {prm}"
                        if bg_mode == "keep_scene":
                            assert "removed" not in prm_low
                            if z_id:
                                assert "is partially preserved, keeping <Picture 1>'s environment" in prm
                                assert "only one person" in prm_low and "sole person" in prm_low
                                if p_id and c_id:
                                    # All-3 case must merge into 4 Subjects (no hollow 5th ghost Subject!)
                                    assert "<Subject 5>" not in prm
                                    assert "The person in <Picture 2> is <Subject 1>." in prm
                            else:
                                assert "is fully preserved." in prm
                        else:
                            assert "with the background of <picture 1> removed" in prm_low
                            assert "The surrounding background environment" not in prm
                        if not c_id and (p_id or z_id):
                            assert "exact clothing" in prm_low or "exact same clothing" in prm_low
                        if z_id:
                            assert "s-curve stance" in prm_low and "front view" in prm_low
                            if not (p_id and c_id):
                                assert "previous stance" in prm_low
                        if c_id:
                            assert "ivory" in prm_low and "knit" in prm_low

        # Verify pose-aware physical grounding across all 6 solo pose regimes (including P046 lying!)
        regime_samples = [
            ("full_sexy_P001:front", "standing", "feet planted firmly"),
            ("full_single_P061:front", "squatting", "squats lowered to floor level"),
            ("full_sexy_P031:front", "kneeling_allfours", "kneels lowered directly onto"),
            ("full_sexy_P016:front", "sitting", "sits lowered directly onto"),
            ("full_sexy_P046:front", "lying", "rests lowered flat onto"),
            ("upper80v2_P001:front", "upper", "stays anchored at the same grounded position"),
        ]
        for pid, expected_regime, expected_phrase in regime_samples:
            pm = store.resolve_item("pose", pid)
            pd = nodes_mod._describe_pose_en(pm)
            assert nodes_mod._classify_pose_regime(pm, pd) == expected_regime, pid
            prm = nodes_mod._build_auto_prompt(False, False, True, "keep_scene", None, pm)
            assert expected_phrase in prm.lower(), f"{pid}: missing '{expected_phrase}' in {prm}"
            assert "only one person" in prm.lower() and "sole person" in prm.lower()
            if expected_regime == "lying":
                assert "feet planted" not in prm.lower() and "stands at" not in prm.lower()

        # Verify 100% coverage of all 288 poses in pose_geometry.json with ZERO forbidden/sensitive trigger words!
        geom_map = nodes_mod._load_pose_geometry()
        all_group_ids = {g["id"] for g in cat["pose_groups"]}
        assert set(geom_map.keys()) == all_group_ids, (
            f"Coverage mismatch! missing={all_group_ids - set(geom_map.keys())}, extra={set(geom_map.keys()) - all_group_ids}"
        )
        assert len(geom_map) == 288

        import re
        forbidden_patterns = [
            r"\bbreast(s)?\b", r"\bcleavage\b", r"\brear-entry\b", r"\bcowgirl\b",
            r"\bmissionary\b", r"\bdoggy\b", r"\bnipple(s)?\b", r"\bbra\b",
            r"\bcrotch\b", r"\bnude\b", r"\bnaked\b", r"\bbust\b", r"\berotic\b",
            r"\bsexy\b", r"\bsqueezing\b", r"\bcupping\b", r"\bmassaging\b",
            r"\bunhooking\b", r"\bline-art\b", r"\bmannequin\b", r"\bsketch\b",
            r"\bgray\b", r"\bgrey\b", r"\bdslr\b", r"\bphotograph\b",
        ]
        for gid, desc in geom_map.items():
            assert 6 <= len(desc.split()) <= 35, f"Unexpected length for {gid}: {desc}"
            low = desc.lower()
            for pat in forbidden_patterns:
                assert not re.search(pat, low), f"Forbidden pattern {pat} found in {gid}: {desc}"

        # Verify P010, P013, P020 (cute cheeks), and pose_prompt_override!
        p010_desc = nodes_mod._describe_pose_en(store.resolve_item("pose", "full_sexy_P010:front"))
        p013_desc = nodes_mod._describe_pose_en(store.resolve_item("pose", "full_sexy_P013:front"))
        p020_desc = nodes_mod._describe_pose_en(store.resolve_item("pose", "upper80v2_P020:front"))
        override_desc = nodes_mod._describe_pose_en(
            store.resolve_item("pose", "full_sexy_P010:front"),
            override="standing waving both hands up",
        )
        assert "both arms angled inward" in p010_desc.lower() and "front view" in p010_desc.lower()
        assert "behind the back" in p013_desc.lower() and "front view" in p013_desc.lower()
        assert "framing both sides of the face" in p020_desc.lower()
        assert override_desc == "standing waving both hands up, front view"

        # Test PoseAtlasSingleBrowser
        single = nodes_mod.PoseAtlasSingleBrowser()
        s_img, s_mask, s_id, s_info = single.load_single(atlas="costume", asset_id="SPR-0001", quality="full")
        assert tuple(s_img.shape) == (1, 192, 128, 3)
        assert tuple(s_mask.shape) == (1, 192, 128)
        assert s_id == "SPR-0001"
        assert json.loads(s_info)["id"] == "SPR-0001"

    # Verify JS frontend API routes, widget names, and balanced syntax delimiters
    js_path = os.path.join(PLUGIN_DIR, "web", "poseatlas_browser.js")
    with open(js_path, "r", encoding="utf-8") as f:
        js_src = f.read()

    for tok in [
        "/poseatlas_browser/catalog",
        "/poseatlas_browser/refresh",
        "/poseatlas_browser/image",
        "PoseAtlasComboBrowser",
        "PoseAtlasSingleBrowser",
        "portrait_id",
        "costume_id",
        "pose_id",
        "asset_id",
        "quality",
        "atlas",
    ]:
        assert tok in js_src, f"Missing expected frontend token: {tok}"

    verify_js_balance(js_src)
    print("ALL PLUGIN BACKEND & FRONTEND CHECKS PASSED! (4,345 assets indexed & verified)")


def verify_js_balance(s: str) -> None:
    i, n = 0, len(s)
    stack = []

    def scan(end_char=None):
        nonlocal i
        while i < n:
            c = s[i]
            nxt = s[i + 1] if i + 1 < n else ""
            if c == "/" and nxt == "/":
                i += 2
                while i < n and s[i] != "\n":
                    i += 1
                continue
            if c == "/" and nxt == "*":
                i += 2
                while i + 1 < n and not (s[i] == "*" and s[i + 1] == "/"):
                    i += 1
                i += 2
                continue
            if c == "/" and i > 0 and s[i - 1] in "(,=:[!&|?{};\n":
                # JS regex literal
                i += 1
                while i < n and s[i] != "/":
                    if s[i] == "\\":
                        i += 2
                    else:
                        i += 1
                assert i < n, "Unterminated regex literal"
                i += 1
                continue
            if c in ('"', "'"):
                q = c
                i += 1
                while i < n and s[i] != q:
                    if s[i] == "\\":
                        i += 2
                    else:
                        i += 1
                assert i < n, f"Unterminated string {q}"
                i += 1
                continue
            if c == "`":
                i += 1
                while i < n and s[i] != "`":
                    if s[i] == "\\":
                        i += 2
                    elif s[i] == "$" and i + 1 < n and s[i + 1] == "{":
                        i += 2
                        scan("}")
                    else:
                        i += 1
                assert i < n, "Unterminated template literal"
                i += 1
                continue
            if end_char and c == end_char:
                i += 1
                return
            if c in "({[":
                stack.append(c)
            elif c in ")}]":
                assert stack, f"Unmatched {c} at offset {i}"
                op = stack.pop()
                assert {"(": ")", "{": "}", "[": "]"}[op] == c, f"Mismatched {op} vs {c} at {i}"
            i += 1

    scan()
    assert not stack, f"Unclosed delimiters: {stack}"


if __name__ == "__main__":
    main()
