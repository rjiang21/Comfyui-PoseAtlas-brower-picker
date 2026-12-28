"""
HTTP API routes registered on ComfyUI's PromptServer for the PoseAtlas Asset Browser UI.

Endpoints:
  GET  /poseatlas_browser/catalog  -> Full normalized catalog (costumes, poses, portraits, filters)
  POST /poseatlas_browser/refresh  -> Force re-fetch upstream JSON catalogs
  GET  /poseatlas_browser/image    -> Proxy & disk-cache thumbnail or full image by atlas + id
"""

from __future__ import annotations

import asyncio

from .atlas_store import get_store


def register_routes() -> None:
    try:
        from aiohttp import web
        from server import PromptServer
    except Exception as exc:  # noqa: BLE001
        print(f"[PoseAtlas-Browser] Skipped route registration (outside ComfyUI): {exc}")
        return

    routes = PromptServer.instance.routes

    @routes.get("/poseatlas_browser/catalog")
    async def get_catalog(request):
        try:
            loop = asyncio.get_running_loop()
            store = get_store()
            catalog = await loop.run_in_executor(None, store.get_catalog, False)
            return web.json_response(
                {"ok": True, "catalog": catalog},
                headers={"Cache-Control": "public, max-age=300"},
            )
        except Exception as exc:  # noqa: BLE001
            return web.json_response({"ok": False, "error": str(exc)}, status=502)

    @routes.post("/poseatlas_browser/refresh")
    async def refresh_catalog(request):
        try:
            loop = asyncio.get_running_loop()
            store = get_store()
            catalog = await loop.run_in_executor(None, store.get_catalog, True)
            return web.json_response({"ok": True, "totals": catalog["totals"]})
        except Exception as exc:  # noqa: BLE001
            return web.json_response({"ok": False, "error": str(exc)}, status=502)

    @routes.get("/poseatlas_browser/image")
    async def get_image(request):
        atlas = (request.query.get("atlas") or "").strip()
        asset_id = (request.query.get("id") or "").strip()
        quality = (request.query.get("quality") or "thumb").strip()

        if atlas not in ("costume", "pose", "portrait"):
            return web.json_response({"ok": False, "error": "Invalid atlas"}, status=400)
        if quality not in ("thumb", "full"):
            quality = "thumb"
        if not asset_id:
            return web.json_response({"ok": False, "error": "Missing id"}, status=400)

        try:
            loop = asyncio.get_running_loop()
            store = get_store()
            local_path, mime, _ = await loop.run_in_executor(
                None, store.fetch_image_path, atlas, asset_id, quality
            )
            with open(local_path, "rb") as f:
                body = f.read()
            return web.Response(
                body=body,
                content_type=mime,
                headers={"Cache-Control": "public, max-age=86400"},
            )
        except KeyError:
            return web.json_response({"ok": False, "error": f"Unknown asset {atlas}:{asset_id}"}, status=404)
        except Exception as exc:  # noqa: BLE001
            return web.json_response({"ok": False, "error": str(exc)}, status=502)
