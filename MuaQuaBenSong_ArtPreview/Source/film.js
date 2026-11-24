import * as T from 'three';
import {GLTFLoader} from '../vendor/GLTFLoader.js';
const renderer=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true,alpha:false});
renderer.setSize(1120,630);
renderer.outputColorSpace=T.SRGBColorSpace;
renderer.toneMapping=T.ACESFilmicToneMapping;
renderer.toneMappingExposure=1.17;
document.body.appendChild(renderer.domElement);
const scene=new T.Scene(), camera=new T.PerspectiveCamera(30,16/9,.015,140);
scene.background=new T.Color(0xc2c9bd);
scene.fog=new T.FogExp2(0xc2c9bd,.017);
scene.add(new T.HemisphereLight(0xfff6dd,0xa2b8ac,2.15));
const key=new T.DirectionalLight(0xffdeb2,2.6);key.position.set(-3,6,4);scene.add(key);
const rim=new T.DirectionalLight(0xc9e9ed,1.5);rim.position.set(3,4,-3);scene.add(rim);
const floor=new T.Mesh(new T.PlaneGeometry(180,180),new T.MeshStandardMaterial({color:0x788b80,roughness:.99}));
floor.rotation.x=-Math.PI/2;floor.position.y=-.016;scene.add(floor);
const sc=document.createElement('canvas');sc.width=sc.height=128;
const cx=sc.getContext('2d'),gr=cx.createRadialGradient(64,64,1,64,64,63);
gr.addColorStop(0,'rgba(28,36,37,.50)');gr.addColorStop(.32,'rgba(28,36,37,.25)');gr.addColorStop(1,'rgba(28,36,37,0)');
cx.fillStyle=gr;cx.fillRect(0,0,128,128);
const shadow=new T.MeshBasicMaterial({map:new T.CanvasTexture(sc),transparent:true,depthWrite:false});
const loader=new GLTFLoader(), tmp=new T.Vector3();
let stage=new T.Group(), mixers=[],updaters=[],updateCamera=()=>{},shotName='';
scene.add(stage);
function shade(x,z,rx=.6,rz=.42){
 const s=new T.Mesh(new T.PlaneGeometry(rx*2,rz*2),shadow);s.rotation.x=-Math.PI/2;s.position.set(x,-.01,z);stage.add(s);return s;
}
async function model(path,pos=[0,0,0],turn=0,clip,loop=true,delay=0){
 const gl=await loader.loadAsync('../'+path);
 const w=new T.Group();w.position.fromArray(pos);w.rotation.y=turn;w.add(gl.scene);stage.add(w);
 gl.scene.traverse(n=>{if(n.isSkinnedMesh)n.frustumCulled=false});
 let mix,act;
 if(clip){const ac=gl.animations.find(a=>a.name===clip); if(!ac)throw Error(path+' missing '+clip);
   mix=new T.AnimationMixer(gl.scene);act=mix.clipAction(ac);act.play();
   mixers.push(t=>{act.paused=false;const s=Math.max(0,t-delay);mix.setTime(loop?s%ac.duration:Math.min(ac.duration-.00001,s))});
 }
 return {w,root:gl.scene,gl,mix,act};
}
const env='Environment/Models/',chr='Characters/';
function cam(pos,target){camera.position.fromArray(pos);camera.lookAt(...target);camera.updateProjectionMatrix()}
function nodeMatch(root,needle){let match;root.traverse(n=>{if(!match && n.name.toLowerCase().replace(/[^a-z0-9]/g,'').includes(needle))match=n});return match}
function dispose(){stage.traverse(n=>{if(n.geometry)n.geometry.dispose();if(n.material&&n.material!==shadow)for(const m of [].concat(n.material))m.dispose()});scene.remove(stage);stage=new T.Group();scene.add(stage)}
window.stageShot=async function(name){
 dispose();mixers=[];updaters=[];shotName=name;floor.visible=true;
 const bg=name==='village'?0xb6c5ba:name==='door'?0xaab0a2:0xc2c9bd;
 scene.background.setHex(bg);scene.fog.color.setHex(bg);scene.fog.density=.012;
 camera.fov=30;
 if(name==='village'){
  await model('Environment/Riverside_Diorama.glb');
  floor.visible=false;
  scene.background.setHex(0x8da6a8);scene.fog.color.setHex(0xa7b9b9);scene.fog.density=.008;
  const box=new T.Box3().setFromObject(stage),c=box.getCenter(new T.Vector3()),size=box.getSize(new T.Vector3());
  const R=Math.max(size.x,size.z)*1.26;
  updateCamera=t=>{
   if(t<1.9){
    camera.fov=30;const a=.58+t*.035;
    cam([c.x+R*Math.sin(a),c.y+R*.42,c.z+R*Math.cos(a)],[c.x,c.y-1.0,c.z]);
   }else{
    camera.fov=54;const step=(t-1.9)*.25;
    cam([-7.89+step,1.77,3.31-step*.3],[-1.11,1.42,.26]);
   }
  };
 }else if(name==='cast'){
  await Promise.all([
   model(chr+'civil_female.glb',[-.77,0,.06],.17,'RegainBalance',false),
   model(chr+'civil_male.glb',[.02,0,-.05],-.04,'Idle'),
   model(chr+'teammate.glb',[.88,0,.12],-.25,'Guide',false,.4)]);
  for(const x of [-.77,.02,.88])shade(x,.02,.35,.25);
  updateCamera=t=>cam([.32-.1*t,1.24,4.2-.03*t],[.13,.88,0]);
 }else if(name==='wardrobe'){
  const layout=[['Canvas_Satchel',-.25,-.05,.0],['Soft_Brim_Hat',.19,.03,-.6],['Rubber_Sandals',.42,.22,.3],['Check_Scarf',.065,-.13,-.4]];
  await Promise.all(layout.map(([file,x,z,y])=>model('Costume/'+file+'.glb',[x,0,z],y)));
  for(const [file,x,z] of layout)shade(x,z,.18,.13);
  updateCamera=t=>cam([.64+.03*t,.62,1.55-.09*t],[.04,.19,0]);
 }else if(name==='door'){
  const [door,arms]=await Promise.all([model(env+'Door_Assembly.glb',[0,0,0],0,'Open',false,1.0),model(chr+'first_person_arms.glb',[0,0,0],Math.PI,'OpenDoor',false)]);
  const handle=nodeMatch(door.root,'handlecontact');
  const grasp=nodeMatch(arms.root,'gripr')||nodeMatch(arms.root,'handr');
  if(!handle||!grasp)throw Error('Door and hand contact anchors missing');
  const hp=new T.Vector3(),gp=new T.Vector3(),base=new T.Vector3();
  mixers.forEach(fn=>fn(.95));stage.updateMatrixWorld(true);
  handle.getWorldPosition(hp);grasp.getWorldPosition(gp);base.copy(hp).sub(gp);arms.w.position.copy(base);
  updaters.push(t=>{arms.w.position.copy(base);stage.updateMatrixWorld(true);
    handle.getWorldPosition(hp);grasp.getWorldPosition(gp);
    const weight=Math.min(1,Math.max(0,(t-.54)/.32))*Math.min(1,Math.max(0,(2.52-t)/.42));
    arms.w.position.addScaledVector(hp.clone().sub(gp),weight);});
  camera.fov=73;
  updateCamera=t=>{
    const p=arms.w.position;
    cam([p.x,p.y+1.49,p.z+.025],[p.x+.032,p.y+1.07,p.z-.59]);
  };
 }else if(name==='help'){
  await model('Scenes/Assistance.glb',[0,0,0],0,'Help_Civilian_Stand',false);
  for(const z of [-.35,.35])shade(0,z,.36,.24);
  updateCamera=t=>cam([3.55-.035*t,1.30+.02*t,1.52-.10*t],[0,.88,.04]);
 }else if(name==='escort'){
  const group=await model('Scenes/Escort.glb',[0,0,0],0,'Escort_To_Landing',false);
  for(const name of ['DongDoi','NguoiDanNu','NguoiDanNam']){
    const actor=group.root.getObjectByName(name),disk=shade(0,0,.36,.24);
    if(actor)updaters.push(()=>{actor.getWorldPosition(tmp);disk.position.x=tmp.x;disk.position.z=tmp.z;});
  }
  updateCamera=t=>{const z=-2.1+Math.max(0,t-.3)*.66;cam([3.05-.10*t,1.49,2.8+z],[0,.93,z])};
 }else if(name==='ferry'){
  const boat=await model(env+'Sampan.glb',[0,0,0],0,'Idle_On_Water');
  const box=new T.Box3().setFromObject(boat.w),c=box.getCenter(new T.Vector3()),size=box.getSize(new T.Vector3());
  const R=Math.max(size.x,size.z)*1.29;floor.position.y=box.min.y-.035;
  updateCamera=t=>{const a=.67+t*.08;cam([c.x+R*Math.cos(a),c.y+R*.35,c.z+R*Math.sin(a)],c.toArray())};
 }
 if(name!=='ferry')floor.position.y=-.016;
 const village=name==='village';
 scene.children.find(x=>x.isHemisphereLight).intensity=village?1.4:1.8;
 key.color.setHex(village?0xe2e4db:0xffe8cd);key.intensity=village?1.95:2.4;
 renderer.toneMappingExposure=village?.98:1.12;
 return true;
}
window.frameAt=function(t){
 for(const set of mixers)set(t);
 stage.updateMatrixWorld(true); for(const update of updaters)update(t);
 updateCamera(t);renderer.render(scene,camera);
 return renderer.domElement.toDataURL('image/jpeg',.9).split(',')[1];
};
window.readyForFilm=true;
