#!/usr/bin/env python3
"""
Bolero — Project Website
Serves the public-facing website for the Bolero ECDLP Solver.
"""
import os
import sys
import markdown
import argparse
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

BASE_DIR = Path(__file__).parent
PROJECT_DIR = BASE_DIR.parent
DOCS_DIR = PROJECT_DIR / "docs"

app = FastAPI(title="Bolero ECDLP Solver", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

# Markdown extensions for tables, code highlighting, TOC
MD_EXTENSIONS = ["tables", "fenced_code", "codehilite", "toc", "attr_list"]


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/paper", response_class=HTMLResponse)
async def paper(request: Request):
    return _render_doc(request, "GivCurve_Test_Report.md", "GivCurve Test Report")


@app.get("/api-docs", response_class=HTMLResponse)
async def api_docs(request: Request):
    return _render_doc(request, "Server.API.Reference.md", "Server API Reference")


@app.get("/math", response_class=HTMLResponse)
async def math_context(request: Request):
    return _render_doc(request, "ECDLP_GPU_Solver_Context.md", "Mathematical Context")


@app.get("/download")
async def download():
    zip_path = PROJECT_DIR / "Bolero_Source.zip"
    if zip_path.exists():
        return FileResponse(
            path=str(zip_path),
            filename="Bolero_Source.zip",
            media_type="application/zip"
        )
    return HTMLResponse("<h1>Download not available yet</h1>", status_code=404)


def _render_doc(request: Request, filename: str, title: str):
    md_path = DOCS_DIR / filename
    if not md_path.exists():
        return HTMLResponse(f"<h1>{filename} not found</h1>", status_code=404)
    with open(md_path, "r", encoding="utf-8") as f:
        md_content = f.read()
    html_content = markdown.markdown(md_content, extensions=MD_EXTENSIONS)
    return templates.TemplateResponse("doc.html", {
        "request": request,
        "title": title,
        "content": html_content,
    })


if __name__ == "__main__":
    import uvicorn
    parser = argparse.ArgumentParser(description="Bolero Website Server")
    parser.add_argument("--port", type=int, default=32754)
    parser.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args()
    print(f"Bolero Website starting on {args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)
