"""Private web upload: a single-page uploader + JSON API.

Security model: one shared secret, SHORTFORGE_UPLOAD_TOKEN (required — the app refuses to
start without it). Send it as `Authorization: Bearer <token>`; download links accept
`?token=`. Binds to 127.0.0.1 by default — put it behind HTTPS (Tailscale, Cloudflare
Tunnel, or a reverse proxy) before exposing it. This is NOT multi-user auth.
"""
from __future__ import annotations

import hmac
import logging
import os
import re
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from .config import load_brands, load_platforms, load_settings
from .intake import VIDEO_EXTS, DuplicateSource, IntakeError, ingest_file
from .pipeline import run_job
from .storage import JobStore

log = logging.getLogger(__name__)
_SAFE = re.compile(r"^[A-Za-z0-9_.-]+$")


def create_app(store: Optional[JobStore] = None, token: Optional[str] = None,
               runner: Optional[Callable[..., object]] = None) -> FastAPI:
    store = store or JobStore()
    token = token or os.environ.get("SHORTFORGE_UPLOAD_TOKEN")
    if not token or len(token) < 16:
        raise RuntimeError("Set SHORTFORGE_UPLOAD_TOKEN (>=16 chars) before starting the web server.")
    settings = load_settings()
    max_bytes = int((settings.get("web") or {}).get("max_upload_mb", 2048)) * 1024 * 1024
    workers = int((settings.get("render") or {}).get("workers", 2))
    pool = ThreadPoolExecutor(max_workers=workers)
    app = FastAPI(title="ShortForge", docs_url=None, redoc_url=None)

    def auth(request: Request, t: Optional[str] = Query(None, alias="token")) -> None:
        header = request.headers.get("authorization", "")
        supplied = header[7:] if header.lower().startswith("bearer ") else (t or "")
        if not hmac.compare_digest(supplied.encode(), token.encode()):
            raise HTTPException(401, "invalid token")

    run = runner or run_job

    def _run(job_id: str, from_stage: Optional[str] = None) -> None:
        try:
            run(store, job_id, from_stage=from_stage)
        except Exception:  # noqa: BLE001 — status is recorded on the job
            log.exception("job %s failed", job_id)

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _PAGE

    @app.get("/api/config", dependencies=[Depends(auth)])
    def config():
        return {
            "brands": [{"id": b.id, "name": b.display_name, "platforms": b.default_platforms} for b in load_brands().values()],
            "platforms": [{"id": p.id, "name": p.display_name} for p in load_platforms().values()],
        }

    @app.post("/api/jobs", dependencies=[Depends(auth)])
    async def upload(brand: str = Form(...), platforms: str = Form(""), files: list[UploadFile] = File(...)):
        if brand not in load_brands():
            raise HTTPException(400, f"unknown brand {brand}")
        plats = [p for p in platforms.split(",") if p] or None
        results = []
        for uf in files:
            name = Path(uf.filename or "upload.mp4").name
            if Path(name).suffix.lower() not in VIDEO_EXTS:
                results.append({"file": name, "error": "unsupported file type"})
                continue
            tmpdir = Path(tempfile.mkdtemp(dir=store.root))
            tmp = tmpdir / ("upload" + Path(name).suffix.lower())
            size = 0
            with open(tmp, "wb") as fh:
                while chunk := await uf.read(1 << 20):
                    size += len(chunk)
                    if size > max_bytes:
                        break
                    fh.write(chunk)
            if size > max_bytes:
                shutil.rmtree(tmpdir, ignore_errors=True)
                results.append({"file": name, "error": f"over {max_bytes // 2**20} MB limit"})
                continue
            try:
                job = ingest_file(store, tmp, brand, plats, origin="upload", original_name=name, move=True)
                pool.submit(_run, job.id)
                results.append({"file": name, "job_id": job.id})
            except DuplicateSource as d:
                results.append({"file": name, "job_id": d.job_id, "duplicate": True})
            except (IntakeError, KeyError, Exception) as e:  # noqa: BLE001
                results.append({"file": name, "error": str(e)})
            finally:
                shutil.rmtree(tmpdir, ignore_errors=True)
        return {"results": results}

    @app.get("/api/jobs", dependencies=[Depends(auth)])
    def jobs(limit: int = 50):
        return [_summary(j) for j in store.list()[:limit]]

    @app.get("/api/jobs/{job_id}", dependencies=[Depends(auth)])
    def job(job_id: str):
        _check(job_id)
        j = store.load(job_id)
        out = _summary(j)
        plan = store.path(job_id, "plan.json")
        if plan.exists():
            import json
            out["plan"] = json.loads(plan.read_text())
        return out

    @app.post("/api/jobs/{job_id}/rerun", dependencies=[Depends(auth)])
    def rerun(job_id: str, from_stage: str = Query("plan", alias="from")):
        _check(job_id)
        if from_stage not in ("transcribe", "analyze", "plan", "render", "export"):
            raise HTTPException(400, "bad stage")
        pool.submit(_run, job_id, from_stage)
        return {"queued": job_id, "from": from_stage}

    @app.get("/api/jobs/{job_id}/files/{name}", dependencies=[Depends(auth)])
    def file(job_id: str, name: str):
        _check(job_id)
        if not _SAFE.match(name):
            raise HTTPException(400, "bad name")
        p = store.dir(job_id) / "exports" / name
        if not p.is_file():
            raise HTTPException(404)
        return FileResponse(p, filename=f"{job_id}-{name}")

    def _check(job_id: str) -> None:
        if not _SAFE.match(job_id) or not store.path(job_id, "job.json").exists():
            raise HTTPException(404, "no such job")

    def _summary(j) -> dict:
        return {
            "id": j.id, "brand": j.brand, "status": j.status, "platforms": j.platforms,
            "file": j.source.original_name if j.source else None,
            "created_at": j.created_at.isoformat(),
            "stages": {k: {"status": v.status, "error": v.error, "by": v.handled_by} for k, v in j.stages.items()},
            "exports": [{"platform": e.platform, "file": Path(e.path).name, "duration": round(e.duration, 1),
                         "cover": f"{e.platform}_cover.jpg", "meta": f"{e.platform}.json", "warnings": e.warnings}
                        for e in j.exports],
        }

    return app


_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>ShortForge</title>
<style>
:root{--bg:#0f1115;--fg:#e8e8ea;--mut:#9aa0aa;--card:#181b21;--line:#2a2e37;--acc:#ffc400;--bad:#ff5d5d;--ok:#4cd98a}
@media (prefers-color-scheme: light){:root{--bg:#f6f6f7;--fg:#16181d;--mut:#5b616b;--card:#fff;--line:#e2e4e8;--acc:#b98a00;--bad:#c62828;--ok:#1b8a4b}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,-apple-system,Segoe UI,Inter,sans-serif}
main{max-width:880px;margin:0 auto;padding:24px 16px}h1{font-size:22px;margin:0 0 4px}p.sub{color:var(--mut);margin:0 0 20px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin-bottom:16px}
label{display:block;font-size:13px;color:var(--mut);margin:10px 0 4px}input,select,button{font:inherit}
input[type=password],select{width:100%;padding:8px 10px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg)}
.row{display:flex;gap:12px;flex-wrap:wrap}.row>div{flex:1;min-width:200px}
.chips label{display:inline-flex;gap:6px;align-items:center;color:var(--fg);margin-right:14px}
#drop{border:2px dashed var(--line);border-radius:10px;padding:26px;text-align:center;color:var(--mut);cursor:pointer;margin-top:12px}
#drop.over{border-color:var(--acc);color:var(--fg)}
button{background:var(--acc);color:#111;border:0;border-radius:6px;padding:9px 16px;font-weight:600;cursor:pointer;margin-top:12px}
table{width:100%;border-collapse:collapse;font-size:14px}td,th{padding:8px 6px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
.s-done{color:var(--ok)}.s-failed{color:var(--bad)}.s-running,.s-pending{color:var(--acc)}a{color:var(--acc)}.mut{color:var(--mut);font-size:13px}
</style></head><body><main>
<h1>ShortForge</h1><p class="sub">Upload raw clips → finished Reels, Shorts and TikToks.</p>
<div class="card"><label for="tok">Access token</label><input id="tok" type="password" placeholder="SHORTFORGE_UPLOAD_TOKEN" autocomplete="current-password">
<div class="row"><div><label for="brand">Brand</label><select id="brand"></select></div>
<div><label>Platforms</label><div class="chips" id="plats"></div></div></div>
<div id="drop" tabindex="0">Drop video files here or click to choose<input id="file" type="file" accept="video/*" multiple hidden></div>
<div id="msg" class="mut"></div></div>
<div class="card"><table><thead><tr><th>Clip</th><th>Brand</th><th>Status</th><th>Outputs</th></tr></thead><tbody id="jobs"></tbody></table></div>
</main><script>
const $=s=>document.querySelector(s);let T='';try{T=localStorage.getItem('sf_tok')||''}catch(e){}$('#tok').value=T;
$('#tok').onchange=e=>{T=e.target.value;try{localStorage.setItem('sf_tok',T)}catch(e){}init()};
const api=(p,o={})=>fetch(p,{...o,headers:{...(o.headers||{}),Authorization:'Bearer '+T}}).then(r=>{if(!r.ok)throw new Error(r.status);return r.json()});
let cfg=null;
async function init(){if(!T)return;try{cfg=await api('/api/config')}catch(e){$('#msg').textContent='Token rejected.';return}
$('#brand').innerHTML=cfg.brands.map(b=>`<option value="${b.id}">${b.name}</option>`).join('');$('#brand').onchange=setPlats;setPlats();refresh()}
function setPlats(){const b=cfg.brands.find(x=>x.id==$('#brand').value);$('#plats').innerHTML=cfg.platforms.map(p=>`<label><input type="checkbox" value="${p.id}" ${b.platforms.includes(p.id)?'checked':''}>${p.name}</label>`).join('')}
const drop=$('#drop');drop.onclick=()=>$('#file').click();drop.onkeydown=e=>{if(e.key==='Enter')$('#file').click()};
drop.ondragover=e=>{e.preventDefault();drop.classList.add('over')};drop.ondragleave=()=>drop.classList.remove('over');
drop.ondrop=e=>{e.preventDefault();drop.classList.remove('over');send(e.dataTransfer.files)};$('#file').onchange=e=>send(e.target.files);
async function send(files){if(!files.length)return;const fd=new FormData();fd.append('brand',$('#brand').value);
fd.append('platforms',[...document.querySelectorAll('#plats input:checked')].map(i=>i.value).join(','));for(const f of files)fd.append('files',f);
$('#msg').textContent='Uploading '+files.length+' file(s)…';try{const r=await api('/api/jobs',{method:'POST',body:fd});
$('#msg').textContent=r.results.map(x=>x.file+': '+(x.error||(x.duplicate?'already processed':'queued'))).join(' · ')}catch(e){$('#msg').textContent='Upload failed ('+e.message+')'}refresh()}
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
async function refresh(){try{const js=await api('/api/jobs');$('#jobs').innerHTML=js.map(j=>{const st=Object.entries(j.stages).find(([k,v])=>v.status==='running'||v.status==='failed');
const outs=j.exports.map(e=>`<a href="/api/jobs/${j.id}/files/${e.file}?token=${encodeURIComponent(T)}">${e.platform}</a> <span class="mut">${e.duration}s</span>`).join('<br>');
return `<tr><td>${esc(j.file)}<div class="mut">${esc(j.id)}</div></td><td>${esc(j.brand)}</td><td class="s-${j.status}">${j.status}${st?'<div class="mut">'+esc(st[0])+(st[1].error?': '+esc(st[1].error):'')+'</div>':''}</td><td>${outs}</td></tr>`}).join('')}catch(e){}}
init();setInterval(refresh,4000);
</script></body></html>"""
