"""Render the finished modules using the same bundled Three.js as the riverside preview."""
import asyncio
import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import urllib.request
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path

import websockets
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/"MuaQuaBenSong_ArtPreview/Source"))
from capture_film import QuietHandler, DebugClient, font

ITEMS=[("Door_Assembly","Cửa gỗ và bản lề"),("Shutter_Wall","Vách cửa sổ"),("Timber_Wall","Vách ván đứng"),("House_Post","Cột buộc mây"),
       ("Thatched_Roof","Mái lá dừa nước"),("Porch_Floor","Sàn hiên"),("Bamboo_Fence","Hàng rào tre")]
PAGE=b"""<script type=importmap>{"imports":{"three":"./vendor/three.module.min.js"}}</script><script type=module>
import * as T from 'three';import {GLTFLoader} from './vendor/GLTFLoader.js';
const r=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});r.setSize(620,470);
r.setClearColor(0xe6e4dd);r.toneMapping=T.ACESFilmicToneMapping;r.toneMappingExposure=1.12;
const loader=new GLTFLoader();
window.part=async function(key) {
 const sc=new T.Scene(),g=await loader.loadAsync('./Models/Modules/'+key+'.glb');sc.add(g.scene);
 if(key==='Door_Assembly'){const mix=new T.AnimationMixer(g.scene);mix.clipAction(g.animations[0]).play();mix.setTime(.92)}
 const box=new T.Box3().setFromObject(g.scene), c=box.getCenter(new T.Vector3());
 const v=new T.Vector3(...(key==='Porch_Floor'?[.39,.80,1]:key==='Thatched_Roof'?[.65,.57,1]:key==='House_Post'?[.7,.24,1]:[.39,.27,1])).normalize();
 const cam=new T.OrthographicCamera(-1,1,1,-1,.02,100);cam.position.copy(c).addScaledVector(v,10);cam.lookAt(c);cam.updateMatrixWorld();
 const cs=[];for(const x of [box.min.x,box.max.x])for(const y of [box.min.y,box.max.y])for(const z of [box.min.z,box.max.z])cs.push(new T.Vector3(x,y,z).applyMatrix4(cam.matrixWorldInverse));
 const ext=new T.Box3().setFromPoints(cs).getSize(new T.Vector3()),aspect=620/470;
 const h=Math.max(ext.y,ext.x/aspect)*.58;cam.left=-aspect*h;cam.right=aspect*h;cam.top=h;cam.bottom=-h;cam.updateProjectionMatrix();
 sc.add(new T.HemisphereLight(0xfff8ed,0x8b8f7a,2.4));let sun=new T.DirectionalLight(0xffedcf,3.4);sun.position.set(-3,7,5);sc.add(sun);
 r.render(sc,cam);let data=r.domElement.toDataURL('image/jpeg',.94).split(',')[1];
 g.scene.traverse(o=>{if(o.geometry)o.geometry.dispose();for(const m of [].concat(o.material||[])){for(const t of Object.values(m))if(t?.isTexture)t.dispose();m.dispose()}});return data;
};window.ready=true;</script>"""


class Handler(QuietHandler):
    def do_GET(self):
        if self.path=="/modules-preview":
            self.send_response(200);self.send_header("Content-Type","text/html");self.end_headers();self.wfile.write(PAGE)
        else: super().do_GET()


async def render():
    server=ThreadingHTTPServer(("127.0.0.1",0),partial(Handler,directory=str(ROOT)))
    threading.Thread(target=server.serve_forever,daemon=True).start()
    paths=[os.getenv("CHROME",""),r"C:\Program Files\Google\Chrome\Application\chrome.exe",r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]
    exe=next(Path(p) for p in paths if p and Path(p).is_file())
    plate=Image.new("RGB",(1510,862),"#f2f0e9");draw=ImageDraw.Draw(plate)
    draw.text((36,21),"Cấu kiện nhà ven sông",font=font("segoeuil.ttf",44),fill="#283d35")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        chrome=subprocess.Popen([str(exe),"--headless","--remote-debugging-port=0","--disable-background-networking","--disable-sync","--disable-extensions","--no-first-run","--disable-component-update","--use-gl=angle","--use-angle=swiftshader","--enable-unsafe-swiftshader","--user-data-dir="+td,"about:blank"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            portfile=Path(td)/"DevToolsActivePort"
            for _ in range(120):
                if portfile.exists(): break
                await asyncio.sleep(.1)
            port=portfile.read_text().splitlines()[0]
            target=json.load(urllib.request.urlopen("http://127.0.0.1:"+port+"/json/list",timeout=7))[0]
            async with websockets.connect(target["webSocketDebuggerUrl"],max_size=10000000,ping_interval=None) as sock:
                c=DebugClient(sock);await c.call("Runtime.enable");await c.call("Page.navigate",{"url":f"http://127.0.0.1:{server.server_port}/modules-preview"})
                for _ in range(160):
                    if await c.js("Boolean(window.ready)"):break
                    await asyncio.sleep(.12)
                for i,(key,label) in enumerate(ITEMS):
                    data=await c.js("part("+json.dumps(key)+")")
                    pic=Image.open(io.BytesIO(base64.b64decode(data)))
                    cols=4 if i<4 else 3
                    row=i//4;col=i if i<4 else i-4
                    w=(1510-72-(cols-1)*14)//cols
                    h=260 if i<4 else 337
                    x=36+col*(w+14);y=100 if row==0 else 456
                    pic.thumbnail((w,h),Image.Resampling.LANCZOS)
                    draw.rectangle((x,y,x+w,y+h),fill="#e6e4dd")
                    plate.paste(pic,(x+(w-pic.width)//2,y+(h-pic.height)//2))
                    draw.text((x+3,y+h+8),label,font=font("segoeuib.ttf",21),fill="#36443b")
            plate.save(ROOT/"Previews/Cau_kien_nha.jpg",quality=94)
        finally:
            chrome.terminate();chrome.wait(10);server.shutdown();server.server_close()


if __name__=="__main__": asyncio.run(render())
