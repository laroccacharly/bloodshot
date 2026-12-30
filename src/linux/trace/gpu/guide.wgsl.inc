// Mid-shutter pinhole correspondence, never stochastic path samples. Reuse
// the path strip's binding and storage before tracing any beauty samples.
struct GuidePixel {
    normalZ:vec4f, tintRough:vec4f, localSecond:vec4f,
    echoVisibility:vec4f, displacementFlux:vec4f,
    id:u32, subject:u32, kind:u32, valid:u32,
}
@group(0) @binding(7) var<storage,read_write> guides:array<GuidePixel>;

fn guideTransmission(primaryRay:Ray,first:Hit,front:Surface,g:ptr<function,GuidePixel>) {
    (*g).kind=2u;
    (*g).tintRough.w=0.;
    var r=primaryRay;
    var h=first;
    var s=front;
    var z=h.t;
    for(var j=0u;j<8u;j++) {
        let ior=objects[h.id].medium.w;
        if(ior<=1.) {
            (*g).subject=h.id;
            (*g).echoVisibility=vec4f(s.local,0.);
            let shift=(primaryRay.o+primaryRay.d*z-s.point)*pose(first.id,.5).dual;
            (*g).displacementFlux=vec4f(shift,0.);
            return;
        }
        let eta=select(ior,1./ior,s.front);
        let ci=saturate(-dot(s.axes[2],r.d));
        let ct=sqrt(saturate(1.-eta*eta*(1.-ci*ci)));
        if(ct<=0.) {return;}
        r=Ray(surfOffset(s,-s.geometric),unit(eta*r.d+(eta*ci-ct)*s.axes[2]));
        h=intersect(r,.5,1u,far);
        if(h.id==none) {return;}
        z+=h.t*select(1.,1./ior,s.front);
        (*g).localSecond.w+=h.t;
        s=surface(h,r,.5,0.,basis(r.d),false,false);
    }
}
fn guideReflection(r:Ray,s:Surface,g:ptr<function,GuidePixel>) {
    let m=objects[(*g).id];
    (*g).kind=1u;
    if(s.water>.01) {
        (*g).normalZ=vec4f(select(s.geometric,s.coatAxes[2],m.scatter.w!=0.),(*g).normalZ.w);
        (*g).tintRough.w=0.;
    }
    let ray=Ray(surfOffset(s,s.geometric),reflect(r.d,(*g).normalZ.xyz));
    let h=intersect(ray,.5,reflectionMask(m.closeY.w),far);
    if(h.id==none) {return;}
    let obj=pose(h.id,.5);
    (*g).subject=h.id;
    (*g).localSecond.w=h.t;
    (*g).echoVisibility=vec4f((ray.o+ray.d*h.t-obj.origin)*obj.dual,0.);
}
// Same fixed emitter coordinates and quadrature as guide.c. No MIS, probe
// weighting or random visibility: reprojection compares successive proxies.
fn guideLighting(s:Surface,view:vec3f,g:ptr<function,GuidePixel>) {
    if(cam.lights==0u || peak(s.emission)>0.) {return;}
    let l=finish((*g).id,s,view);
    let p=surfOffset(s,s.geometric);
    let choose=(1.+cam.envP)*.5;
    let center=propose(p,p,vec3f(0),.5,.5,choose,false,false);
    if(center.pdf>0.) {
        let nd=dot(s.axes[2],center.d);
        if(nd>0.) {
            (*g).echoVisibility.w=luma(visibilityFrom(Ray(p,center.d),center.length,.5,0.,center.skip));
        } else if(l.through>0. && nd<0.) {
            let bp=surfOffset(s,-s.geometric);
            let back=propose(bp,bp,vec3f(0),.5,.5,choose,false,false);
            if(back.pdf>0. && dot(s.axes[2],back.d)<0.) {
                (*g).echoVisibility.w=luma(visibilityFrom(Ray(bp,back.d),back.length,.5,0.,back.skip));
            }
        }
    }
    if((center.delta && cam.lights==1u) || (l.ps>0. && s.rough<.32)) {return;}
    let x=vec4f(.069431844,.330009478,.669990522,.930568156);
    let weight=vec4f(.173927423,.326072577,.326072577,.173927423);
    var flux=0.;
    for(var k=0u;k<16u;k++) {
        let i=k%4u;let j=k/4u;
        let selector=cam.envP+(1.-cam.envP)*((f32((k*7u)%16u)+.5)/16.);
        let t=propose(p,p,vec3f(0),x[i],x[j],selector,false,false);
        if(t.pdf<=0.) {continue;}
        let f=evaluate(l,t.d,s.axes);
        let v=luma((f.matte+f.spec*t.specularScale)*t.power)/t.pdf;
        if(v>0.) {flux+=v*weight[i]*weight[j];}
    }
    (*g).displacementFlux.w=flux;
}
@compute @workgroup_size(8,8)
fn guide(@builtin(global_invocation_id) id:vec3u) {
    if(id.x>=cam.size.x || id.y>=cam.rows) {return;}
    let p=vec2u(id.x,id.y+cam.origin);
    let axes=mat3x3f(cam.guideRight.xyz,cam.guideUp.xyz,cam.guideForward.xyz);
    let slope=cam.guideEyeSlope.w;
    let xy=(vec2f(p)*2.+1.-vec2f(cam.size))*vec2f(1,-1);
    let d=axes[2]+(xy.x*axes[0]+xy.y*axes[1])*(slope/f32(cam.size.y));
    let r=Ray(cam.guideEyeSlope.xyz,d/sqrt(dot(d,d)));
    // The principal hit orders coplanar triangles by authored index.
    let h=guidePrimary(r);
    var g:GuidePixel;
    g.id=h.id;g.subject=none;g.valid=1u;
    g.tintRough=vec4f(1,1,1,-1);
    g.normalZ.w=60000.;
    if(h.id!=none) {
        let m=objects[h.id];
        let s=surface(h,r,.5,2.*slope*h.t/f32(cam.size.y),axes,false,true);
        g.normalZ=vec4f(s.axes[2],h.t*dot(axes[2],r.d));
        g.localSecond=vec4f(s.local,0.);
        g.tintRough.w=s.rough;
        if(hasGlass && m.medium.w>1. && m.lamp.w>.5) {
            guideTransmission(r,h,s,&g);
        } else if(s.water>.01 || (s.metal>.25 && s.rough<.25)) {
            guideReflection(r,s,&g);
        } else {
            if(m.finish.w==0. && peak(s.emission)==0.) {
                var ga=s.base;
                if(s.ao<1.) {ga*=mix(s.ao,1.,s.metal);}
                if(hasFuzz && m.fuzz.w>0.) {
                    let ef=fuzzLtcLookup(max(1.e-5,saturate(dot(-r.d,s.axes[2]))),clamp(m.surface.x,.01,1.)).z;
                    ga=mix(ga,saturate(m.fuzz.xyz)*s.ao,saturate(saturate(m.fuzz.w)*ef));
                }
                g.tintRough=vec4f(max(ga,vec3f(.002)),s.rough);
            }
            if(m.finish.w<=0.) {guideLighting(s,-r.d,&g);}
        }
    }
    guides[id.y*cam.size.x+id.x]=g;
}
