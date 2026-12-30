// GPU temporal slot packing, multi-prior reprojection, and OIDN f16 packing.
// Mirrors src/linux/trace/project.c and src/linux/trace/oidn.c on device memory.
const GAP:u32=0xffffffffu;
const MIXED:u32=0xfffffffeu;
const PANE_IMG:u32=0xfffffffdu;

struct Pixel {
    total:vec4f, normalZ:vec4f, tintRough:vec4f,
    id:u32, samples:u32, second:f32, third:f32,
    worst:vec4f, next:vec4f,
}
struct GuidePixel {
    normalZ:vec4f, tintRough:vec4f, localSecond:vec4f,
    echoVisibility:vec4f, displacementFlux:vec4f,
    id:u32, subject:u32, kind:u32, valid:u32,
}
fn isFin(v:f32)->bool { return (bitcast<u32>(v)&0x7fffffffu)<0x7f800000u; }
fn isFin3(v:vec3f)->bool { return all((bitcast<vec3u>(v)&vec3u(0x7fffffffu))<vec3u(0x7f800000u)); }
fn fin3(v:vec3f)->vec3f { return select(vec3f(0.),v,(bitcast<vec3u>(v)&vec3u(0x7fffffffu))<vec3u(0x7f800000u)); }
fn luma3(c:vec3f)->f32 { return 0.2126*c.x+0.7152*c.y+0.0722*c.z; }
fn peak3(v:vec3f)->f32 { return max(v.x,max(v.y,v.z)); }
fn unit3(v:vec3f)->vec3f { return v*inverseSqrt(max(1.e-32,dot(v,v))); }

// --- Pass 1: pack_raw (copies Pixel.total into slot_raw and marks Mixed on slot_guide) ---
struct PackRawParams { width:u32, rows:u32, origin:u32, count:u32, draws:u32, pad0:u32, pad1:u32, pad2:u32, }
@group(0) @binding(0) var<uniform> prCam:PackRawParams;
@group(0) @binding(1) var<storage,read> prPixels:array<Pixel>;
@group(0) @binding(2) var<storage,read_write> prRaw:array<vec4f>;
@group(0) @binding(3) var<storage,read_write> prGuide:array<GuidePixel>;
@group(0) @binding(4) var<storage,read_write> prStatus:array<atomic<u32>>;

@compute @workgroup_size(8,8)
fn pack_raw(@builtin(global_invocation_id) tid:vec3u) {
    if(tid.x>=prCam.width || tid.y>=prCam.rows) {return;}
    let si=tid.y*prCam.width+tid.x;
    let di=(prCam.origin+tid.y)*prCam.width+tid.x;
    let p=prPixels[si];
    if(p.samples==0u || p.samples>prCam.count) {
        atomicOr(&prStatus[0],1u);
        return;
    }
    if(!isFin3(p.total.xyz) || !isFin(p.total.w)) {
        atomicOr(&prStatus[0],2u);
        return;
    }
    let g=prGuide[di];
    if(g.valid!=1u || (g.id!=GAP && g.id>=prCam.draws) ||
       (g.subject!=GAP && g.subject>=prCam.draws) || g.kind>2u) {
        atomicOr(&prStatus[0],4u);
        return;
    }
    prRaw[di]=p.total;
    if(g.id!=p.id) {
        prGuide[di].id=MIXED;
        prGuide[di].tintRough=vec4f(1.,1.,1.,g.tintRough.w);
    }
}

// --- Pass 2: project (fused multi-prior OIDN nearest-neighbor temporal merge) ---
struct GpuPriorObj {
    poseX:vec4f, poseY:vec4f, poseZ:vec4f, poseO:vec4f,
    nX:vec4f, nY:vec4f, nZ:vec4f,
}
struct ProjParams {
    width:u32, height:u32, priorCount:u32, objCount:u32,
    singleBounce:u32, pad0:u32, pad1:u32, pad2:u32,
    gamma:f32, pad3:f32, pad4:f32, pad5:f32,
    eyeSlope:array<vec4f,3>,
    rightExp:array<vec4f,3>,
    upInvH:array<vec4f,3>,
    fwdScale:array<vec4f,3>,
}
@group(0) @binding(0) var<uniform> pj:ProjParams;
@group(0) @binding(1) var<storage,read> pjObjs:array<GpuPriorObj>;
@group(0) @binding(2) var<storage,read> curRaw:array<vec4f>;
@group(0) @binding(3) var<storage,read> curGuide:array<GuidePixel>;
@group(0) @binding(4) var<storage,read> p0Raw:array<vec4f>;
@group(0) @binding(5) var<storage,read> p0Guide:array<GuidePixel>;
@group(0) @binding(6) var<storage,read> p1Raw:array<vec4f>;
@group(0) @binding(7) var<storage,read> p1Guide:array<GuidePixel>;
@group(0) @binding(8) var<storage,read> p2Raw:array<vec4f>;
@group(0) @binding(9) var<storage,read> p2Guide:array<GuidePixel>;
@group(0) @binding(10) var<storage,read_write> outRaw:array<vec4f>;

fn mulObj(o:GpuPriorObj,v:vec3f)->vec3f { return o.poseX.xyz*v.x+o.poseY.xyz*v.y+o.poseZ.xyz*v.z; }
fn ptObj(o:GpuPriorObj,v:vec3f)->vec3f { return o.poseO.xyz+mulObj(o,v); }
fn priorNorm(o:GpuPriorObj,n:vec3f)->vec3f {
    if(o.poseO.w>0.5) {return n;}
    return unit3(o.nX.xyz*n.x+o.nY.xyz*n.y+o.nZ.xyz*n.z);
}
fn projScreen(k:u32,pt:vec3f,halfW:f32,halfH:f32)->vec2f {
    let q=pt-pj.eyeSlope[k].xyz;
    let z=dot(pj.fwdScale[k].xyz,q);
    if(z<=0.) {return vec2f(-2.,-2.);}
    return vec2f(halfW,halfH)+vec2f(dot(pj.rightExp[k].xyz,q),-dot(pj.upInvH[k].xyz,q))*(pj.fwdScale[k].w/z);
}
fn virtHit(base:u32,g:GuidePixel,n:vec3f)->vec3f {
    let front=pjObjs[base+g.id];
    let real=ptObj(pjObjs[base+g.subject],g.echoVisibility.xyz);
    if(g.kind==2u) {return real+mulObj(front,g.displacementFlux.xyz);}
    return real-2.*dot(real-ptObj(front,g.localSecond.xyz),n)*n;
}
fn priorGuideAt(k:u32,idx:u32)->GuidePixel {
    if(k==0u) {return p0Guide[idx];}
    if(k==1u) {return p1Guide[idx];}
    return p2Guide[idx];
}
fn priorRawAt(k:u32,idx:u32)->vec4f {
    if(k==0u) {return p0Raw[idx];}
    if(k==1u) {return p1Raw[idx];}
    return p2Raw[idx];
}
@compute @workgroup_size(8,8)
fn project(@builtin(global_invocation_id) tid:vec3u) {
    let w=pj.width;let h=pj.height;
    if(tid.x>=w || tid.y>=h) {return;}
    let p=tid.y*w+tid.x;
    var acc=curRaw[p];
    if(pj.priorCount==0u) {outRaw[p]=acc;return;}
    let g=curGuide[p];
    if(g.id>=MIXED) {outRaw[p]=acc;return;}
    let fw=f32(w);let fh=f32(h);
    let halfW=(fw-1.)*0.5;let halfH=(fh-1.)*0.5;
    var mass=1.;
    var haveStats=false;
    var sMean=vec3f(0.);var sBaseVar=vec3f(0.);
    for(var k=0u;k<pj.priorCount;k++) {
        let base=k*pj.objCount;
        let obj=pjObjs[base+g.id];
        let anchor=ptObj(obj,g.localSecond.xyz);
        let depth=dot(pj.fwdScale[k].xyz,anchor-pj.eyeSlope[k].xyz);
        let expected=priorNorm(obj,g.normalZ.xyz);
        var pos=vec2f(-2.,-2.);
        if(g.kind!=0u) {
            if(g.subject!=GAP) {
                pos=projScreen(k,virtHit(base,g,expected),halfW,halfH);
            } else {
                var found=false;
                for(var r=1;r<=4 && !found;r++) {
                    for(var j=-r;j<=r && !found;j++) {
                        for(var i=-r;i<=r;i++) {
                            if(abs(j)!=r && abs(i)!=r) {continue;}
                            let ax=i32(tid.x)+i;let cy=i32(tid.y)+j;
                            if(ax<0 || ax>=i32(w) || cy<0 || cy>=i32(h)) {continue;}
                            let z=curGuide[u32(cy)*w+u32(ax)];
                            if(z.kind!=g.kind || z.subject==GAP || z.id!=g.id ||
                               dot(g.normalZ.xyz,z.normalZ.xyz)<0.995) {continue;}
                            let zn=priorNorm(pjObjs[base+z.id],z.normalZ.xyz);
                            pos=projScreen(k,virtHit(base,z,zn),halfW,halfH)-vec2f(f32(i),f32(j));
                            found=true;break;
                        }
                    }
                }
                if(!found) {pos=projScreen(k,anchor,halfW,halfH);}
            }
        } else {
            pos=projScreen(k,anchor,halfW,halfH);
        }
        if(!(pos.x>-0.75 && pos.x<fw-0.25 && pos.y>-0.75 && pos.y<fh-0.25)) {continue;}
        let nx=clamp(i32(floor(pos.x+0.5)),0,i32(w)-1);
        let ny=clamp(i32(floor(pos.y+0.5)),0,i32(h)-1);
        let qidx=u32(ny)*w+u32(nx);
        let pg=priorGuideAt(k,qidx);
        if(pg.id!=g.id || pg.subject!=g.subject || pg.kind!=g.kind ||
           abs(pg.tintRough.w-g.tintRough.w)>0.08 || dot(pg.normalZ.xyz,expected)<0.975 ||
           abs(pg.echoVisibility.w-g.echoVisibility.w)>0.12 ||
           peak3(abs(g.tintRough.xyz-pg.tintRough.xyz))>0.18) {continue;}
        if(pg.kind==0u) {
            let tilt=max(0.1,abs(dot(pg.normalZ.xyz,pj.fwdScale[k].xyz)));
            if(abs(depth-pg.normalZ.w)>depth*(0.003+2.*pj.upInvH[k].w/tilt)) {continue;}
        } else if(pg.subject!=GAP) {
            let to=pjObjs[base+pg.subject];
            let delta=mulObj(to,pg.echoVisibility.xyz-g.echoVisibility.xyz);
            let px=(pg.normalZ.w+pg.localSecond.w)*pj.upInvH[k].w;
            if(dot(delta,delta)>16.*px*px) {continue;}
        }
        let rawTap=priorRawAt(k,qidx);
        var scale=max(g.tintRough.xyz,vec3f(0.015))/max(pg.tintRough.xyz,vec3f(0.015));
        let pastFlux=pg.displacementFlux.w;
        if(pastFlux>1.e-5 && g.displacementFlux.w>0.) {
            let ratio=g.displacementFlux.w/pastFlux;
            if(ratio>1.5 || ratio<0.66667) {continue;}
            let dir=select(clamp(pastFlux*pj.rightExp[k].w/max(0.01,luma3(rawTap.xyz)),0.,1.),1.,pj.singleBounce!=0u);
            scale=vec3f(mix(1.,ratio,dir));
        }
        let tapRgb=max(rawTap.xyz*scale,vec3f(0.));
        let ls=luma3(scale);
        let tapW=rawTap.w*ls*ls;
        if(!haveStats) {
            var sum=vec3f(0.);var sum2=vec3f(0.);var cnt=0.;
            let y0=max(0,i32(tid.y)-1);let y1=min(i32(h)-1,i32(tid.y)+1);
            let x0=max(0,i32(tid.x)-1);let x1=min(i32(w)-1,i32(tid.x)+1);
            for(var b=y0;b<=y1;b++) {
                let rb=u32(b)*w;
                for(var a=x0;a<=x1;a++) {
                    let ni=rb+u32(a);
                    if(curGuide[ni].id!=g.id) {continue;}
                    let rv=curRaw[ni].xyz;
                    sum+=rv;sum2+=rv*rv;cnt+=1.;
                }
            }
            sMean=sum/cnt;
            sBaseVar=sum2/cnt-sMean*sMean+vec3f(curRaw[p].w);
            haveStats=true;
        }
        let dev=sqrt(max(vec3f(0.),sBaseVar+vec3f(tapW)));
        let radius=pj.gamma*(dev+vec3f(0.01)+0.05*sMean);
        let clamped=clamp(tapRgb,sMean-radius,sMean+radius);
        acc+=vec4f(clamped,tapW);
        mass+=1.;
    }
    if(mass>1.) {acc=vec4f(acc.xyz/mass,acc.w/(mass*mass));}
    outRaw[p]=acc;
}

// --- Pass 3: oidn_pack (firefly clamp + emitter bypass + tight HALF3 f16 packing) ---
struct OidnPackParams { width:u32, height:u32, allowBypass:u32, halfPairs:u32, }
@group(0) @binding(0) var<uniform> op:OidnPackParams;
@group(0) @binding(1) var<storage,read> opRaw:array<vec4f>;
@group(0) @binding(2) var<storage,read> opGuide:array<GuidePixel>;
@group(0) @binding(3) var<storage,read_write> opPacked:array<u32>;
@group(0) @binding(4) var<storage,read_write> opBypass:array<vec4f>;
@group(0) @binding(5) var<storage,read_write> opStatus:array<atomic<u32>>;

struct PackedPx { col:vec3f, alb:vec3f, nrm:vec3f, alpha:f32, }
fn sortAsc(v:ptr<function,array<f32,8>>,n:u32) {
    for(var i=1u;i<n;i++) {
        let key=(*v)[i];
        var j=i;
        while(j>0u && (*v)[j-1u]>key) {(*v)[j]=(*v)[j-1u];j--;}
        (*v)[j]=key;
    }
}
fn sortedMed(v:array<f32,8>,n:u32)->f32 {
    let m=n>>1u;
    return select(0.5*(v[m-1u]+v[m]),v[m],(n&1u)!=0u);
}
fn evalOidnPx(px:u32,py:u32)->PackedPx {
    let w=op.width;let h=op.height;
    let idx=py*w+px;
    let d=opRaw[idx];
    let g=opGuide[idx];
    var lit=clamp(fin3(d.xyz),vec3f(0.),vec3f(65000.));
    let varFin=isFin(d.w);
    let alpha=clamp(select(1.,d.w,varFin),0.,65000.);
    let centerEmit=isFin(g.tintRough.w) && g.tintRough.w<-0.99;
    let cy=luma3(lit);
    if(!centerEmit && cy>0.4 && w>=2u && h>=2u) {
        var ys:array<f32,8>;
        var cnt=0u;var ge=0u;
        let y0=max(0,i32(py)-1);let y1=min(i32(h)-1,i32(py)+1);
        let x0=max(0,i32(px)-1);let x1=min(i32(w)-1,i32(px)+1);
        for(var qy=y0;qy<=y1 && ge<2u;qy++) {
            let rb=u32(qy)*w;
            for(var qx=x0;qx<=x1;qx++) {
                if(u32(qx)==px && u32(qy)==py) {continue;}
                let ni=rb+u32(qx);
                let nr=opGuide[ni].tintRough.w;
                if(isFin(nr) && nr<-0.99) {continue;}
                let ny=luma3(clamp(fin3(opRaw[ni].xyz),vec3f(0.),vec3f(65000.)));
                if(ny>=cy) {ge++;if(ge>=2u) {break;}}
                ys[cnt]=ny;cnt++;
            }
        }
        if(ge<2u && cnt>=3u) {
            sortAsc(&ys,cnt);
            let med=sortedMed(ys,cnt);
            let secondMax=ys[cnt-2u];
            var ds:array<f32,8>;
            for(var i=0u;i<cnt;i++) {ds[i]=abs(ys[i]-med);}
            sortAsc(&ds,cnt);
            let sigma=1.4826*sortedMed(ds,cnt);
            let cap=max(med+8.*max(sigma,0.05+0.25*med),secondMax);
            if(cy>cap) {lit*=cap/cy;}
        }
    }
    let col=clamp(fin3(lit),vec3f(0.),vec3f(65000.));
    let mean2=dot(lit,lit)*(1./3.);
    let singleId=g.id!=GAP && g.id!=MIXED && g.id!=PANE_IMG;
    let bypass=op.allowBypass!=0u && centerEmit && singleId && g.tintRough.w<-0.999 &&
        isFin3(g.normalZ.xyz) && isFin(g.normalZ.w) && dot(g.normalZ.xyz,g.normalZ.xyz)<1.e-8 &&
        g.normalZ.w>0. && g.normalZ.w<10000. && varFin && alpha>=0. && alpha<64900. &&
        alpha<=1.e-4*mean2;
    var oCol=col;
    var oAlb=clamp(fin3(g.tintRough.xyz),vec3f(0.),vec3f(1.));
    var oNrm=g.normalZ.xyz;
    if(bypass) {
        var rs:array<f32,8>;var gs:array<f32,8>;var bs:array<f32,8>;
        var sAlb=vec3f(0.);var sNrm=vec3f(0.);
        var cnt=0u;var partial=false;
        let y0=max(0,i32(py)-1);let y1=min(i32(h)-1,i32(py)+1);
        let x0=max(0,i32(px)-1);let x1=min(i32(w)-1,i32(px)+1);
        for(var qy=y0;qy<=y1 && !partial;qy++) {
            let rb=u32(qy)*w;
            for(var qx=x0;qx<=x1;qx++) {
                if(u32(qx)==px && u32(qy)==py) {continue;}
                let ni=rb+u32(qx);
                let ng=opGuide[ni];
                if(isFin(ng.tintRough.w) && ng.tintRough.w<-0.99) {continue;}
                if(!isFin(ng.tintRough.w) || ng.tintRough.w<0. || !isFin3(ng.normalZ.xyz) ||
                   ng.normalZ.z<-1.25 || dot(ng.normalZ.xyz,ng.normalZ.xyz)<0.9 || ng.id==MIXED) {
                    partial=true;break;
                }
                let nc=clamp(fin3(opRaw[ni].xyz),vec3f(0.),vec3f(65000.));
                rs[cnt]=nc.x;gs[cnt]=nc.y;bs[cnt]=nc.z;
                sAlb+=clamp(fin3(ng.tintRough.xyz),vec3f(0.),vec3f(1.));
                sNrm+=ng.normalZ.xyz;
                cnt++;
            }
        }
        if(!partial && cnt>0u) {
            sortAsc(&rs,cnt);sortAsc(&gs,cnt);sortAsc(&bs,cnt);
            oCol=vec3f(sortedMed(rs,cnt),sortedMed(gs,cnt),sortedMed(bs,cnt));
            let inv=1./f32(cnt);
            oAlb=sAlb*inv;oNrm=sNrm*inv;
        }
        atomicAdd(&opStatus[1],1u);
        opBypass[idx]=vec4f(col,alpha);
    } else if(op.allowBypass!=0u) {
        opBypass[idx]=vec4f(-1.,0.,0.,alpha);
    }
    var n=oNrm;
    if(!isFin3(n) || n.z<-1.25) {n=vec3f(0.);}
    else {
        let l=sqrt(dot(n,n));
        if(l>1.) {n/=l;}
        n=clamp(n,vec3f(-1.),vec3f(1.));
    }
    return PackedPx(oCol,oAlb,n,alpha);
}
fn storeHalfPair(base:u32,pairIdx:u32,a:vec3f,b:vec3f) {
    let o=base+3u*pairIdx;
    opPacked[o]=pack2x16float(vec2f(a.x,a.y));
    opPacked[o+1u]=pack2x16float(vec2f(a.z,b.x));
    opPacked[o+2u]=pack2x16float(vec2f(b.y,b.z));
}
@compute @workgroup_size(8,8)
fn oidn_pack(@builtin(global_invocation_id) tid:vec3u) {
    let hw=op.width>>1u;
    if(tid.x>=hw || tid.y>=op.height) {return;}
    let x0=tid.x<<1u;
    let a=evalOidnPx(x0,tid.y);
    let b=evalOidnPx(x0+1u,tid.y);
    let pairIdx=tid.y*hw+tid.x;
    let stride3=3u*op.halfPairs;
    storeHalfPair(0u,pairIdx,a.col,b.col);
    storeHalfPair(stride3,pairIdx,a.alb,b.alb);
    storeHalfPair(2u*stride3,pairIdx,a.nrm,b.nrm);
    let alphaBase=3u*stride3;
    let p0=tid.y*op.width+x0;
    opPacked[alphaBase+p0]=bitcast<u32>(a.alpha);
    opPacked[alphaBase+p0+1u]=bitcast<u32>(b.alpha);
}
