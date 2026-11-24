"""Render actual GLB poses using local Three.js and headless Chromium."""
import argparse
import asyncio
import base64
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import websockets
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
PREVIEW=ROOT/"Preview"
PREVIEW.mkdir(exist_ok=True)
TMP=Path(os.environ.get("TEMP",tempfile.gettempdir()))/"mua_qua_ben_song_render"
TMP.mkdir(exist_ok=True)
SHOTS=[
 ("village",4.2,"Làng ven sông","Đường bùn, mái nhà và bến gỗ"),
 ("cast",3,"Ba người ở bến sông","Hai người dân và người đồng đội"),
 ("wardrobe",2,"Đồ mang theo","Khăn rằn, túi vải, mũ mềm và dép quai"),
 ("door",3.2,"Mở cửa","Bàn tay tiếp cận tay nắm và kéo cánh cửa"),
 ("help",3.4,"Đỡ người dân","Chuyển trọng lượng từ thế ngồi lên đứng"),
 ("escort",5,"Cùng ra bến","Đồng đội dẫn hai người dân đi qua"),
 ("ferry",2.6,"Chiếc đò","Thân gỗ và nhịp lắc trên mặt nước")]
FPS=15


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self,*args): pass


class DebugClient:
    def __init__(self,socket):
        self.socket=socket;self.seq=0
    async def call(self,method,params=None):
        self.seq+=1; seq=self.seq
        await self.socket.send(json.dumps(dict(id=seq,method=method,params=params or {})))
        while True:
            m=json.loads(await asyncio.wait_for(self.socket.recv(),120))
            if m.get("id")==seq:
                if "error" in m: raise RuntimeError(m["error"])
                return m.get("result")
            if m.get("method")=="Runtime.exceptionThrown":
                print(str(m["params"]["exceptionDetails"])[:800],flush=True)
    async def js(self,expression):
        r=await self.call("Runtime.evaluate",{"expression":expression,"returnByValue":True,"awaitPromise":True})
        if "exceptionDetails" in r: raise RuntimeError(r.get("result",r))
        return r["result"].get("value")


def font(name,size):
    return ImageFont.truetype(str(Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"/name),size)


def label(image,title,sub,index):
    # Reserve a lower caption area so even small props remain visible.
    canvas=Image.new("RGB",(1120,700),"#1e3330");canvas.paste(image,(0,0))
    draw=ImageDraw.Draw(canvas);draw.rectangle((45,647,47,682),fill="#deb478")
    draw.text((61,636),title,font=font("segoeuib.ttf",27),fill="#fff7e9")
    draw.text((62,670),sub,font=font("segoeui.ttf",15),fill="#c8d2c6")
    draw.text((1076,654),f"{index+1}  /  7",anchor="ra",font=font("segoeui.ttf",19),fill="#d9c3a3")
    return canvas


def sheet():
    use=["village","cast","door","help","escort","ferry"]
    if any(not (PREVIEW/(n+".jpg")).exists() for n in use):return
    im=Image.new("RGB",(1260,850),"#f3f0e8");d=ImageDraw.Draw(im)
    d.text((40,23),"Mưa Qua Bến Sông",font=font("segoeuil.ttf",51),fill="#233c37")
    d.text((42,92),"BỘ MẪU 3D   /   NHÂN VẬT, BỐI CẢNH VÀ CHUYỂN ĐỘNG",font=font("segoeuib.ttf",18),fill="#52645e")
    for i,n in enumerate(use):
        row,col=divmod(i,3);x=40+col*397;y=155+row*319
        pic=Image.open(PREVIEW/(n+".jpg")).convert("RGB")
        pic=pic.resize((382,215),Image.Resampling.LANCZOS);im.paste(pic,(x,y))
        info=next(s for s in SHOTS if s[0]==n)
        d.text((x,y+226),info[2],font=font("segoeuib.ttf",22),fill="#263f3b")
        # Wrap captions to two lines when needed.
        line=""; yy=y+259
        for word in info[3].split():
            if d.textlength((line+" "+word).strip(),font=font("segoeui.ttf",16))>376:
                d.text((x,yy),line,font=font("segoeui.ttf",16),fill="#55625d");yy+=21;line=""
            line=(line+" "+word).strip()
        d.text((x,yy),line,font=font("segoeui.ttf",16),fill="#55625d")
    im.crop((0,0,1260,790)).save(PREVIEW/"Bo_mau_3D.jpg",quality=93)


async def run(args):
    server=ThreadingHTTPServer(("127.0.0.1",0),partial(QuietHandler,directory=str(ROOT)))
    threading.Thread(target=server.serve_forever,daemon=True).start()
    exe=next((Path(p) for p in [os.environ.get("CHROME",""),r"C:\Program Files\Google\Chrome\Application\chrome.exe",r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"] if p and Path(p).is_file()),None)
    if not exe:raise RuntimeError("Set CHROME to a local Chromium executable")
    with tempfile.TemporaryDirectory(dir=TMP,ignore_cleanup_errors=True) as temp:
        chrome=subprocess.Popen([str(exe),"--headless","--remote-debugging-port=0","--no-first-run","--disable-extensions","--disable-background-networking","--disable-sync","--disable-component-update","--use-gl=angle","--use-angle=swiftshader","--enable-unsafe-swiftshader","--user-data-dir="+temp,"about:blank"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            active=Path(temp)/"DevToolsActivePort"
            for _ in range(100):
                if active.exists():break
                if chrome.poll() is not None:raise RuntimeError("Headless Chrome exited on startup")
                await asyncio.sleep(.12)
            port=active.read_text().splitlines()[0]
            pages=json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list",timeout=7))
            async with websockets.connect(next(p["webSocketDebuggerUrl"] for p in pages if p["type"]=="page"),max_size=16000000,ping_interval=None) as ws:
                c=DebugClient(ws)
                await c.call("Runtime.enable")
                await c.call("Page.navigate",{"url":f"http://127.0.0.1:{server.server_port}/Source/film.html"})
                for _ in range(160):
                    if await c.js("Boolean(window.readyForFilm)"):break
                    await asyncio.sleep(.14)
                else:raise RuntimeError("WebGL scene did not start")
                for i,(name,duration,title,sub) in enumerate(SHOTS):
                    if args.shots and name not in args.shots:continue
                    if args.resume and (TMP/(name+".mp4")).exists():continue
                    print("Rendering",name,flush=True)
                    await c.js("stageShot("+json.dumps(name)+")")
                    mid={"village":1.3,"cast":1.2,"wardrobe":.5,"door":1.3,"help":1.1,"escort":2.1,"ferry":1.1}[name]
                    data=await c.js(f"frameAt({mid})")
                    (PREVIEW/(name+".jpg")).write_bytes(base64.b64decode(data))
                    if name=="village":
                        sample=await c.js("frameAt(2.65)")
                        (PREVIEW/"Duong_vao_lang.jpg").write_bytes(base64.b64decode(sample))
                    if args.stills:continue
                    enc=subprocess.Popen(["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","1120x700","-r",str(FPS),"-i","-","-an","-c:v","libx264","-preset","fast","-crf","21","-pix_fmt","yuv420p","-threads","3",str(TMP/(name+".mp4"))],stdin=subprocess.PIPE)
                    try:
                        for frame in range(round(FPS*duration)):
                            data=await c.js(f"frameAt({frame/FPS})")
                            img=Image.open(io.BytesIO(base64.b64decode(data)))
                            enc.stdin.write(label(img,title,sub,i).tobytes())
                    finally:enc.stdin.close()
                    if enc.wait(): raise RuntimeError("ffmpeg failed")
                sheet()
            if not args.stills and all((TMP/(s[0]+".mp4")).is_file() for s in SHOTS):
                concat=TMP/"shots.txt";concat.write_text("".join(f"file '{s[0]}.mp4'\n" for s in SHOTS))
                subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-y","-f","concat","-safe","1","-i",str(concat),"-c","copy","-movflags","+faststart",str(PREVIEW/"Mua_Qua_Ben_Song.mp4")],check=True)
        finally:
            chrome.terminate();chrome.wait(10);server.shutdown();server.server_close()


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--stills",action="store_true");p.add_argument("--resume",action="store_true");p.add_argument("--shots",nargs="+");asyncio.run(run(p.parse_args()))
