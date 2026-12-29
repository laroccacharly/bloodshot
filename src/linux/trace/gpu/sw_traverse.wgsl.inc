fn quantizeTime(t:f32)->f32 {return t;}
fn traverse(r:Ray,t:f32,mask:u32,start:f32,end:f32)->Hit {
    return traverseSw(r,t,mask,start,end);
}
