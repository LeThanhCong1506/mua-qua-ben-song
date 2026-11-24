// Start isolated local instances, render each chosen asset, and optionally save a screenshot.
// node Source/verify_gallery.mjs [--shot path.png] [--all | folder/asset.glb ...]
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {existsSync, mkdtempSync, readFileSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {dirname, resolve, join} from 'node:path';
import {fileURLToPath} from 'node:url';

const root=resolve(dirname(fileURLToPath(import.meta.url)),'..');
const args=process.argv.slice(2);
let shot=null;
if(args[0]==='--shot'){args.shift();shot=resolve(args.shift());}
const all=args.includes('--all');
const local=process.env.LOCALAPPDATA||'';
const browser=[process.env.CHROME_PATH,
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  join(local,'ms-playwright/chromium-1140/chrome-win/chrome.exe'),
  '/usr/bin/google-chrome','/usr/bin/chromium'].find(e=>e&&existsSync(e));
if(!browser)throw Error('Set CHROME_PATH to a Chromium browser.');
const delay=ms=>new Promise(r=>setTimeout(r,ms));
let chrome,service,socket;
try{
  service=spawn(process.env.PYTHON||'python',['-u',join(root,'viewer_server.py'),'--port','0','--no-browser'],{cwd:root,windowsHide:true});
  service.stderr.resume();
  const [line]=await once(service.stdout,'data');
  const url=String(line).match(/http:\/\/127\.0\.0\.1:\d+\/index\.html/)?.[0];
  service.stdout.resume();
  if(!url)throw Error('Viewer server failed.');
  const profile=mkdtempSync(join(tmpdir(),'mqbs-gallery-'));
  chrome=spawn(browser,['--headless=new','--disable-background-networking','--no-first-run','--no-default-browser-check',
    '--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--remote-debugging-address=127.0.0.1',
    '--remote-debugging-port=0','--user-data-dir='+profile,'--window-size=1360,900','about:blank'],
    {windowsHide:true,stdio:'ignore'});
  const portFile=join(profile,'DevToolsActivePort');
  for(let i=0;i<100&&!existsSync(portFile);i++)await delay(120);
  const cdp='http://127.0.0.1:'+readFileSync(portFile,'utf8').split(/\r?\n/)[0];
  const endpoint=(await(await fetch(cdp+'/json/list')).json()).find(p=>p.type==='page');
  socket=new WebSocket(endpoint.webSocketDebuggerUrl);
  await once(socket,'open');
  const pending=new Map(),exceptions=[];
  socket.onmessage=e=>{const msg=JSON.parse(e.data);
    if(msg.id&&pending.has(msg.id)){const {ok,fail}=pending.get(msg.id);pending.delete(msg.id);if(msg.error)fail(Error(msg.error.message));else ok(msg.result);}
    if(msg.method==='Runtime.exceptionThrown')exceptions.push(msg.params.exceptionDetails.exception?.description||msg.params.exceptionDetails.text);
  };
  let id=0;
  function command(method,params={}){return new Promise((ok,fail)=>{id++;pending.set(id,{ok,fail});socket.send(JSON.stringify({id,method,params}));});}
  const evaluate=async expression=>(await command('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true})).result.value;
  await command('Page.enable');await command('Runtime.enable');
  await command('Emulation.setDeviceMetricsOverride',{width:1360,height:900,deviceScaleFactor:1,mobile:false});
  const catalog=await(await fetch(new URL('/catalog.json',url))).json();
  const featured='Environment/Riverside_Diorama.glb';
  const files=all?catalog.map(e=>e.path).sort((a,b)=>Number(b===featured)-Number(a===featured)):args.length?args:[catalog[0]?.path];
  if(!files[0])throw Error('No assets in the catalog.');
  for(let i=0;i<files.length;i++){
    const path=files[i];const next=new URL(url);next.searchParams.set('asset',path);
    if(i===0)await command('Page.navigate',{url:next.href});
    else{const button=JSON.stringify(path);await evaluate('Array.from(document.querySelectorAll("nav button")).find(b=>b.dataset.path==='+button+')?.click()');}
    let state='';
    for(let k=0;k<240;k++){
      await delay(250);
      state=await evaluate('document.body?.dataset.ready');
      if(state==='true'||state==='error')break;
    }
    if(state!=='true')throw Error(path+' '+state+' '+(await evaluate('document.querySelector("#notice")?.textContent'))+' '+exceptions.join(' '));
    if(await evaluate('document.querySelector("nav button[aria-current=true]")?.dataset.path')!==path)throw Error('Incorrect asset: '+path);
    const details=await evaluate('({name:document.getElementById("modelName").textContent, clips:document.getElementById("clip").options.length, animated:!document.getElementById("clip").disabled})');
    if(path===featured){
      for(const cameraIndex of [0,1,2,3]){
        const ok=await evaluate(`(()=>{const v=document.getElementById('view');v.value='camera-${cameraIndex}';v.dispatchEvent(new Event('change'));return v.value==='camera-${cameraIndex}';})()`);
        if(!ok)throw Error('Authored camera missing: '+cameraIndex);
        await evaluate("new Promise(r=>requestAnimationFrame(r))");
      }
      await evaluate("document.getElementById('view').value='default'; document.getElementById('view').dispatchEvent(new Event('change'));");
    }
    if(details.animated){
      await evaluate('document.getElementById("play").click(); document.getElementById("scrub").value=400; document.getElementById("scrub").dispatchEvent(new Event("input"));');
      if(all){
        const ok=await evaluate(`(()=>{const c=document.getElementById('clip'),s=document.getElementById('scrub');return Array.from(c.options).every(o=>{c.value=o.value;c.dispatchEvent(new Event('change'));s.value=625;s.dispatchEvent(new Event('input'));return c.value===o.value && document.getElementById('time').textContent.includes('/') && !document.getElementById('play').disabled;});})()`);
        if(!ok)throw Error('Animation control failed: '+path);
      }
    }
    console.log(path+' · '+details.name+' · '+(details.animated?details.clips+' clips':'static'));
    if(i===0&&shot){await delay(500);const {data}=await command('Page.captureScreenshot',{format:'png',fromSurface:true});writeFileSync(shot,Buffer.from(data,'base64'));}
  }
  if(exceptions.length)throw Error(exceptions.join('\n'));
}finally{
  try{socket?.close();}catch{}
  if(chrome)chrome.kill();
  if(service)service.kill();
}
