@group(0) @binding(12) var<storage,read> rqMap:array<u32>;
@group(0) @binding(13) var tlas:acceleration_structure;

fn quantizeTime(t:f32)->f32 {
    if(!hasRqSlices) {return t;}
    let slices=rqMap[3u];
    if(slices==0u) {return t;}
    return (min(floor(t*f32(slices)),f32(slices)-1.)+.5)/f32(slices);
}

fn rqPlaneT(w2o:mat4x3f,ix:u32,org:vec3f,dir:vec3f,ht:f32)->f32 {
    let o=w2o*vec4f(org,1.);
    let d=w2o*vec4f(dir,0.);
    let v0=vertexAt(indexAt(ix)).a.xyz;
    let v1=vertexAt(indexAt(ix+1u)).a.xyz;
    let v2=vertexAt(indexAt(ix+2u)).a.xyz;
    return triPlaneT(d,v0,v1,v2,v0-o,v1-o,v2-o,ht);
}

fn rqTraceOne(as_tlas:acceleration_structure,r:Ray,org:vec3f,t:f32,mask:u32,start:f32,end:f32,flags:u32,cmask:u32)->Hit {
    var tmin=max(start,0.);
    for(var tries=0u;tries<2u;tries++) {
        if(!(end>tmin)) {break;}
        var rq:ray_query;
        rayQueryInitialize(&rq,as_tlas,RayDesc(flags,cmask,tmin,end,org,r.d));
        rayQueryProceed(&rq);
        let c=rayQueryGetCommittedIntersection(&rq);
        if(c.kind==0u) {break;}
        let id=c.instance_custom_data;
        if(mask==2u && c.t>=1.e-2) {return Hit(c.t,vec2f(0),id,0u);}
        let ix=rqMap[rqMap[12u+id]+c.primitive_index];
        if(c.t>=1.e-2) {return Hit(c.t,c.barycentrics,id,ix);}
        let dist=rqPlaneT(c.world_to_object,ix,org,r.d,c.t);
        if(dist>start && dist<=end) {return Hit(dist,c.barycentrics,id,ix);}
        tmin=max(tmin,c.t)*1.0001+1.e-5;
    }
    return Hit(end,vec2f(0),none,none);
}

fn traverse(r:Ray,t:f32,mask:u32,start:f32,end:f32)->Hit {
    var h=Hit(end,vec2f(0),none,none);
    if(!(end>start)) {return h;}
    let flags=select(1u,5u,mask==2u);
    let cmask=mask&255u;
    if(rqMap[10u]!=0u) {
        let s=rqTraceOne(tlas,r,r.o,t,mask,start,h.t,flags,cmask);
        if(s.id!=none) {
            h=s;
            if(mask==2u) {return h;}
        }
    }
    if(hasRqSlices) {
        let slices=rqMap[3u];
        if(slices>0u) {
            let inv=inverseDirection(r.d);
            let mlo=bitcast<vec3f>(vec3u(rqMap[0u],rqMap[1u],rqMap[2u]));
            let mhi=bitcast<vec3f>(vec3u(rqMap[4u],rqMap[5u],rqMap[6u]));
            let p0=(mlo-r.o)*inv;let q0=(mhi-r.o)*inv;
            let tmin=max(start,0.);
            let e0=max(tmin,peak(min(p0,q0)));
            let e1=min(h.t,-peak(-max(p0,q0)));
            if(e0<=e1*1.000001) {
                let sl=min(floor(t*f32(slices)),f32(slices)-1.);
                let step=bitcast<f32>(rqMap[7u]);
                let xoff=(sl-f32(slices/2u))*step;
                let mt0=max(tmin,e0-1.e-4);
                let mt1=min(h.t,e1+1.e-4);
                if(mt1>mt0) {
                    let s=rqTraceMover(r,r.o+vec3f(xoff,0.,0.),t,mask,mt0,mt1,flags,cmask);
                    if(s.id!=none && s.t>start && s.t<=h.t) {
                        h=s;
                        if(mask==2u) {return h;}
                    }
                }
            }
        }
    }
    if(hasRqExact) {
        let mcount=rqMap[8u];
        if(mcount>0u) {
            let inv=inverseDirection(r.d);
            let mlo=bitcast<vec3f>(vec3u(rqMap[0u],rqMap[1u],rqMap[2u]));
            let mhi=bitcast<vec3f>(vec3u(rqMap[4u],rqMap[5u],rqMap[6u]));
            let p0=(mlo-r.o)*inv;let q0=(mhi-r.o)*inv;
            if(max(start,peak(min(p0,q0)))<=min(h.t,-peak(-max(p0,q0)))*1.000001) {
                let mbase=rqMap[9u];
                for(var j=0u;j<mcount;j++) {
                    let q=mbase+8u*j;
                    let mb=Node(bitcast<vec3f>(vec3u(rqMap[q],rqMap[q+1u],rqMap[q+2u])),0u,
                                bitcast<vec3f>(vec3u(rqMap[q+4u],rqMap[q+5u],rqMap[q+6u])),0u);
                    if(!overlaps(mb,r.o,inv,h.t)) {continue;}
                    let id=rqMap[q+3u];
                    if((objects[id].mask&mask)==0u) {continue;}
                    let delta=closeOffset(objects[id].span);
                    let m=pose(id,t);
                    let o=(r.o-m.origin)*m.dual;let d=r.d*m.dual;
                    let invD=inverseDirection(d);
                    let ad=abs(d);
                    let kz=select(select(2u,1u,ad.y>=ad.z),0u,ad.x>=ad.y && ad.x>=ad.z);
                    var kx=select(kz+1u,0u,kz==2u);var ky=select(kx+1u,0u,kx==2u);
                    let dz=d[kz];
                    if(dz==0.) {continue;}
                    if(dz<0.) {let tmp=kx;kx=ky;ky=tmp;}
                    let sz=1./dz;let sx=d[kx]*sz;let sy=d[ky]*sz;
                    var k=objects[id].mesh;
                    while(k!=none) {
                        let b=nodeAt(k);
                        if(!overlaps(b,o,invD,h.t)) {k=b.escape;continue;}
                        if(b.list==none) {k++;continue;}
                        k=b.escape;
                        let count=indexAt(b.list);
                        for(var u=0u;u<count;u++) {
                            let ix=b.list+4u*u+1u;
                            let v0=position(indexAt(ix),delta,t);
                            let v1=position(indexAt(ix+1u),delta,t);
                            let v2=position(indexAt(ix+2u),delta,t);
                            let va=v0-o;let vb=v1-o;let vc=v2-o;
                            let pa=vec2f(va[kx]-sx*va[kz],va[ky]-sy*va[kz]);
                            let pb=vec2f(vb[kx]-sx*vb[kz],vb[ky]-sy*vb[kz]);
                            let pc=vec2f(vc[kx]-sx*vc[kz],vc[ky]-sy*vc[kz]);
                            let u0=wtEdge(pc,pb);let u1=wtEdge(pa,pc);let u2=wtEdge(pb,pa);
                            if((u0<0. || u1<0. || u2<0.) && (u0>0. || u1>0. || u2>0.)) {continue;}
                            let det=u0+u1+u2;
                            if(det==0.) {continue;}
                            let tw=(u0*(sz*va[kz])+u1*(sz*vb[kz])+u2*(sz*vc[kz]))/det;
                            let dist=triPlaneT(d,v0,v1,v2,va,vb,vc,tw);
                            if(!(dist>start && dist<=h.t)) {continue;}
                            if(dist==h.t && (id>h.id || (id==h.id && indexAt(ix+3u)>=indexAt(h.index+3u)))) {continue;}
                            h=Hit(dist,vec2f(u1/det,u2/det),id,ix);
                            if(mask==2u) {return h;}
                        }
                    }
                }
            }
        }
    }
    return h;
}
// Find nearest primary hit via hardware ray_query, then resolve any equal-depth
// coplanar ties in authored order over a thin slab around h0.t.
fn guidePrimary(r:Ray)->Hit {
    let h0=traverse(r,.5,1u,0.,far);
    if(h0.id==none) {return h0;}
    let eps=max(1.e-5,h0.t*1.e-5);
    let sw=traverseSw(r,.5,1u,max(0.,h0.t-eps),h0.t+eps);
    if(sw.id!=none) {return sw;}
    return h0;
}
