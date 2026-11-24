/* Orthographic depth and shadow buffers for the reference contact sheet. */
const fs = require("fs");
const src = fs.readFileSync(0);
const count = src.readUInt32LE(0), width = src.readUInt32LE(4), height = src.readUInt32LE(8);
const front = new Float32Array(src.buffer, src.byteOffset + 12, count * 9);
const light = new Float32Array(src.buffer, src.byteOffset + 12 + count * 36, count * 9);
const colors = new Uint8Array(src.buffer, src.byteOffset + 12 + count * 72, count * 3);
const perspective=process.argv.includes("perspective");
const image = Buffer.alloc(width * height * 3);
const depth = new Float32Array(width * height).fill(-Infinity);
const shadow = new Float32Array(2048 * 2048).fill(-Infinity);
for (let y=0; y<height; y++) {
  const a=y/height;
  for (let x=0; x<width; x++) {
    const i=(y*width+x)*3;
    image[i]=perspective ? 132+62*a : 198+36*a;
    image[i+1]=perspective ? 163+37*a : 215+15*a;
    image[i+2]=perspective ? 169+24*a : 210-a;
  }
}
function pass(vertices,w,h,depths,shade) {
  for (let t=0; t<count; t++) {
    const j=t*9, ax=vertices[j], ay=vertices[j+1], az=vertices[j+2];
    const bx=vertices[j+3],by=vertices[j+4],bz=vertices[j+5],cx=vertices[j+6],cy=vertices[j+7],cz=vertices[j+8];
    const x0=Math.max(0,Math.ceil(Math.min(ax,bx,cx)-.5)),x1=Math.min(w-1,Math.floor(Math.max(ax,bx,cx)-.5));
    const y0=Math.max(0,Math.ceil(Math.min(ay,by,cy)-.5)),y1=Math.min(h-1,Math.floor(Math.max(ay,by,cy)-.5));
    const det=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy);
    if(Math.abs(det)<.00001) continue;
    const u0=(by-cy)/det, v0=(cy-ay)/det, u1=(cx-bx)/det,v1=(ax-cx)/det;
    const dr=shade?colors[t*3]:0, dg=shade?colors[t*3+1]:0, db=shade?colors[t*3+2]:0;
    for(let y=y0; y<=y1;y++){
      let u=u0*(x0+.5-cx)+u1*(y+.5-cy),v=v0*(x0+.5-cx)+v1*(y+.5-cy);
      for(let x=x0;x<=x1;x++,u+=u0,v+=v0){
        const k=1-u-v;
        if(u<-.0000001||v<-.0000001||k<-.0000001) continue;
        const z=u*az+v*bz+k*cz, at=y*w+x;
        if(z<=depths[at]) continue; depths[at]=z;
        if(!shade)continue;
        const U=perspective ? u*az/z : u, V=perspective ? v*bz/z : v, K=perspective ? k*cz/z : k;
        const lx=Math.floor(U*light[j]+V*light[j+3]+K*light[j+6]);
        const ly=Math.floor(U*light[j+1]+V*light[j+4]+K*light[j+7]);
        const lz=U*light[j+2]+V*light[j+5]+K*light[j+8]+.044;
        let blocked=0;
        if(lx>3&&lx<2044&&ly>3&&ly<2044){
          for(let iy=-2;iy<=2;iy+=2)for(let ix=-2;ix<=2;ix+=2)
            if(shadow[(ly+iy)*2048+lx+ix]>lz)blocked++;
        }
        const f=1-blocked*.027,i=at*3;
        image[i]=Math.round(dr*f);image[i+1]=Math.round(dg*(f+.001*blocked));image[i+2]=Math.round(db*(f+.005*blocked));
      }
    }
  }
}
pass(light,2048,2048,shadow,false);
pass(front,width,height,depth,true);
fs.writeFileSync(1,image);
