"""FastAPI application factory & static React SPA mount."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from .. import __version__
from ..config import CUSTOM_STEM_PRESETS, DEREVERB_MODELS, PASS_MODELS, SEPARATION_PRESETS, STEM_META
from .export import router as export_router
from .projects import router as projects_router
from .refine import router as refine_router
from .remix import global_remix_router, router as remix_router
from .score import router as score_router

STATIC_DIST = Path(__file__).resolve().parent.parent / "static_dist"


def create_app() -> FastAPI:
    app = FastAPI(title="DECOMPOST Studio", version=__version__)

    @app.get("/api/meta")
    def get_meta():
        return {
            "version": __version__,
            "presets": SEPARATION_PRESETS,
            "pass_models": PASS_MODELS,
            "dereverb_models": DEREVERB_MODELS,
            "custom_stem_presets": CUSTOM_STEM_PRESETS,
            "stem_meta": STEM_META,
            "modules": [
                {
                    "id": "stems",
                    "number": 1,
                    "label": "Song Decomposter",
                    "status": "active",
                    "description": "Separate, audition, and surgically refine audio stems.",
                },
                {
                    "id": "score",
                    "number": 2,
                    "label": "Stem Notatifier",
                    "status": "active",
                    "description": "Chords, strumming, Guitar/Bass TAB, MusicXML & vocal scripts (reads Finalized Stems).",
                },
                {
                    "id": "remix",
                    "number": 3,
                    "label": "Song Recomposter",
                    "status": "active",
                    "description": "Re-compose finalized stems with chiptune, electronic, acoustic & custom sample kits.",
                },
                {
                    "id": "karaoke",
                    "number": 4,
                    "label": "Karaoke",
                    "status": "planned",
                    "description": "Create and play karaoke tracks with synchronized on-screen vocal callouts and audio visualizers (reads Finalized Stems & Vocal Script).",
                },
            ],
        }

    app.include_router(projects_router)
    app.include_router(refine_router)
    app.include_router(export_router)
    app.include_router(score_router)
    app.include_router(remix_router)
    app.include_router(global_remix_router)

    if STATIC_DIST.is_dir() and (STATIC_DIST / "index.html").exists():
        app.mount("/", StaticFiles(directory=str(STATIC_DIST), html=True), name="static")
    else:
        @app.get("/", response_class=HTMLResponse)
        def fallback_root():
            return (
                "<h3>DECOMPOST Backend Running</h3>"
                "<p>Build the frontend with <code>npm --prefix ui run build</code>.</p>"
            )

    return app


app = create_app()
