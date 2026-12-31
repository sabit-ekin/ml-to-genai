/* Playgrounds · World of neurons: the picture (WebGL 2, no library). window.WorldGL.create(canvas) → a small engine, or null where
   the browser has no WebGL 2. It knows nothing about networks: world.js gives it places and strengths, it draws them.

     E.build({ balls, tiles, links })   places that do not change:  balls [{ x, y, z, r, c: [r, g, b] }], tiles the same with sx, sy, sz,
                                        links [{ a: [x, y, z], b: [x, y, z], bow, gap, seed, w }] (w = half width)
     E.balls / E.tiles / E.links        what changes, one row of 4 numbers each: balls and tiles (value 0..1, hover, dim, silenced),
                                        links (weight −1..1, signal −1..1, visible 0.., gradient −1..1); E.push() sends them to the card
     E.inner(o)                         the inside of the neuron the camera is near (null: none)
     E.draw(s)                          one picture: s = { eye, look, up, fov, shift, t, sky, … }
     E.drawViews(s, fb, views)          the same scene for a headset, straight into its framebuffer fb, once per eye:
                                        views [{ m: view × projection, r, u, f: right, up and forward of the eye, eye, p: its projection
                                        matrix, x, y, w, h: its part of fb }]. No depth of field and no spill of light: a halo stands in for it
     E.prepare()                        makes the headset's programs ahead of the first drawViews
     E.kit = { prog, buf, vao }, E.gen  for a guest that draws something of its own (world-vr.js); E.gen grows when the browser took the
                                        graphics context away and gave it back: then such things must be made again
   Two skies: night (light adds up, bright things bloom) and day (ink on a bright page). Every shader does both with uDay. */
(function () {
  'use strict';
  const V = '#version 300 es\nprecision highp float;\n', NOISE = `
float h31(vec3 p){p=fract(p*.1031);p+=dot(p,p.zyx+31.32);return fract((p.x+p.y)*p.z);}
float vn(vec3 p){vec3 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);
 return mix(mix(mix(h31(i),h31(i+vec3(1,0,0)),f.x),mix(h31(i+vec3(0,1,0)),h31(i+vec3(1,1,0)),f.x),f.y),
  mix(mix(h31(i+vec3(0,0,1)),h31(i+vec3(1,0,1)),f.x),mix(h31(i+vec3(0,1,1)),h31(i+vec3(1,1,1)),f.x),f.y),f.z);}
float fbm(vec3 p){float s=0.,a=.5;for(int i=0;i<5;i++){s+=a*vn(p);p=p*2.03+7.1;a*=.5;}return s;}
`, SIGN = `
uniform vec3 uPos,uNeg,uUp,uDown;
vec3 hue(float s,float back){return back>.5?(s>0.?uUp:uDown):(s>0.?uPos:uNeg);}
`, BEZ = `
in vec3 aA,aB; in vec4 aT; in vec4 aV;   // aT: bow, half width, seed, gap; aV: weight, signal, visible, gradient
vec3 bez(float t){float u=1.-t;vec3 k=vec3(aT.x,0,0);return u*u*u*aA+3.*u*u*t*(aA+k)+3.*u*t*t*(aB-k)+t*t*t*aB;}
`;

  /* ---------- links: ribbons that face the camera, with the signal running through them ---------- */
  const upward = vs => vs.replace('vec3(aT.x,0,0)', 'vec3(0,aT.x,0)');   // links that leave and arrive along y, for a scene that grows upward
  const LINK_V = V + BEZ + `
in vec2 aC; uniform mat4 uVP; uniform vec3 uEye; uniform float uPx,uSig,uBack,uWide,uFade,uFoc,uAp;
out vec4 vD; out float vS,vL,vA,vT,vF; flat out vec2 vG; uniform float uFog;
void main(){
 float t=aC.x; vec3 p=bez(t),q=bez(min(t+.02,1.)),r=bez(max(t-.02,0.)),T=normalize(q-r),E=uEye-p; float d=length(E);
 float k=abs(uBack>.5?aV.w:mix(aV.x,aV.y,uSig)),w=aT.y*(.22+.95*k)*uWide,m=uPx*d*.75,co=uAp*abs(d-uFoc)/uFoc,wd=max(w,m)+co;
 vA=aV.z*min(1.,w/m*1.0)*max(.12,max(w,m)/wd)*smoothstep(uFade*.35,uFade,d); if(aV.z<.004||k<.004)vA*=k<.004?.25:0.;
 vec3 n=cross(T,E/d); float ln=length(n); n=ln>1e-4?n/ln:vec3(0,1,0);
 vF=1./(1.+d*d/(uFog*uFog)); vS=aC.y; vT=t; vL=t*length(aB-aA); vD=aV; vG=vec2(aT.z,aT.w);
 gl_Position=vA<=0.?vec4(2,2,2,1):uVP*vec4(p+n*aC.y*wd*3.,1.);
}`;
  const LINK_F = V + SIGN + `
in vec4 vD; in float vS,vL,vA,vT,vF; flat in vec2 vG; out vec4 o;
uniform float uDay,uTime,uSig,uBack,uGain,uDash,uSpeed,uLam,uWave[6]; uniform vec3 uC1,uC2,uC3,uC4;
void main(){
 float s=vS*3.,core=exp(-s*s*(uDash>0.?1.6:3.2)),halo=exp(-s*s*.42)*.22; bool back=uBack>.5;
 float v=back?vD.w:mix(vD.x,vD.y,uSig),k=abs(v),sg=back?vD.w:vD.x; int g=int(vG.y+.5); vec3 c=g<10?hue(sg,uBack):g==10?uC1:g==11?uC2:g==12?uC3:uC4;
 float dash=sg<0.?smoothstep(.16,.26,abs(fract(vL*uDash)-.5)):1.;   // negative: broken lines, a second cue next to the color
 float run=back?1.-fract((vL+uTime*uSpeed)/uLam+vG.x):fract((vL-uTime*uSpeed)/uLam+vG.x);   // 1 at the head of a pulse, falling off behind it
 float pulse=exp(-(1.-run)*7.)*(back?1.:uSig);
 float wv=g<6?uWave[g]:-1.,wave=wv<0.?0.:exp(-pow((vT-wv)*7.,2.))*2.4;
 float amp=(.10+.9*k)*(1.+pulse*2.2*k)+wave*(.12+k);
 if(uDay>.5){float a=clamp(vA*dash*(core*.92+halo*.35)*(.16+.95*k+.5*pulse*k+wave*.4),0.,1.);o=vec4(mix(c,c*.72,k)*a,a);}
 else{float a=vA*dash*(core+halo)*amp*uGain*vF;vec3 hot=mix(c,vec3(1),clamp((pulse*k+wave*.35)*core*.75,0.,.8));o=vec4(hot*a,0.);}
}`;

  /* ---------- signals: beads of light that travel along the links ---------- */
  const DOT_V = V + BEZ + `
in vec2 aQ; uniform mat4 uVP; uniform vec3 uEye,uX,uY; uniform float uTime,uK,uBack,uSpeed,uSize,uFade,uPx,uFoc,uAp,uEnd; out vec2 vQ; out vec2 vV; flat out float vG; out float vB; uniform float uFog;
void main(){
 float v=uBack>.5?aV.w:aV.y,k=abs(v),L=max(length(aB-aA),.001),t=fract(aT.z+uK+uTime*uSpeed/L); if(uBack>.5)t=1.-t;
 vec3 p=bez(t); float d=length(uEye-p),r=aT.y*uSize*(.35+1.5*sqrt(k)),m=uPx*d*1.6; float a=min(1.,r/m); r=max(r,m); float co=uAp*abs(d-uFoc)/uFoc*1.5,rb=r+co; a*=max(.03,pow(r/rb,1.5)); r=rb; vB=smoothstep(.45,.85,co/rb);
 float ends=smoothstep(0.,.05,t)*smoothstep(1.,uEnd,t); a*=ends*min(aV.z,1.3)*smoothstep(.05,.18,k)*smoothstep(uFade*.35,uFade,d);
 vQ=aQ; vV=vec2(uBack>.5?aV.w:aV.x,a*(.35+k)/(1.+d*d/(uFog*uFog))); vG=aT.w;
 gl_Position=a<.01?vec4(2,2,2,1):uVP*vec4(p+(uX*aQ.x+uY*aQ.y)*r*3.,1.);
}`;
  const DOT_F = V + SIGN + `
in vec2 vQ; in vec2 vV; in float vB; flat in float vG; out vec4 o; uniform float uDay,uBack,uGain; uniform vec3 uC1,uC2,uC3,uC4;
void main(){ float r=length(vQ)*3.; vec3 c=vG<9.5?hue(vV.x,uBack):vG<10.5?uC1:vG<11.5?uC2:vG<12.5?uC3:uC4;
 if(uDay>.5){float a=smoothstep(1.35,1.05,r)*clamp(vV.y*1.6,0.,1.);o=vec4(mix(c*.8,vec3(1),smoothstep(.7,.1,r)*.55)*a,a);}
 else{float g=exp(-r*r*1.5)*1.6+exp(-r*r*.5)*.22,k=smoothstep(1.75,1.5,r)*(.55+.45*smoothstep(1.,1.55,r));g=mix(g,k,vB);o=vec4(mix(c,vec3(1),exp(-r*r*2.5)*.8*(1.-vB))*g*vV.y*uGain*1.5,0.);}
}`;

  /* ---------- neurons: a glassy skin with a nucleus that glows with the output ---------- */
  const BALL_V = V + NOISE + `
in vec3 aN; in vec4 aP; in vec3 aCol; in vec4 aV; uniform mat4 uVP; uniform float uTime,uScale,uWob; out vec3 vN,vP,vC,vO; out vec4 vV;
void main(){ float sd=aP.x*3.1+aP.y*1.7+aP.z*2.3; float w=sin(aN.x*3.1+uTime*.9+sd)*sin(aN.y*3.7-uTime*.7+sd)*sin(aN.z*2.9+uTime*.8);
 vec3 p=aP.xyz+aN*aP.w*uScale*(1.+uWob*w*(.35+aV.x)); vN=aN; vP=p; vO=aN; vC=aCol; vV=aV; gl_Position=aV.z<=.002?vec4(2,2,2,1):uVP*vec4(p,1.); }`;
  const SKIN_F = V + NOISE + `
in vec3 vN,vP,vC,vO; in vec4 vV; out vec4 o; uniform vec3 uEye; uniform float uDay,uTime,uFog,uFoc,uNr;
void main(){ vec3 N=normalize(vN),E=normalize(uEye-vP); float dd=length(uEye-vP),nv=clamp(dot(N,E),0.,1.),f=pow(1.-nv,2.2),a=vV.x,dim=vV.z*(uDay>.5?1.:1./(1.+dd*dd/(uFog*uFog)))*mix(1.,smoothstep(.30,.80,dd/uFoc),uNr),off=vV.w;
 float n=vn(vO*5.+uTime*.12),vein=smoothstep(.09,.0,abs(vn(vO*3.2+3.)-.5))*.5; vec3 L=normalize(vec3(-.4,.8,.45)),H=normalize(L+E); float sp=pow(max(dot(N,H),0.),70.);
 vec3 c=mix(vC,vec3(.45),off*.85);
 if(uDay>.5){ vec3 body=mix(mix(vec3(1),c,.16),c,clamp(a*.8,0.,.8)); float al=(.42+.5*f+.25*a)*dim; body=mix(body,c*.62,f*.75)+sp*.6; body*=.86+.14*n; body=mix(body,c*.4,vV.y*f); o=vec4(body*al,al); }
 else{ vec3 g=c*(f*(.42+1.15*a)+.03+vein*(.05+.35*a)*(1.-f))+mix(c,vec3(1),.35)*a*a*pow(nv,2.5)*.55*(.7+.6*n)+sp*vec3(.75,.85,1.)*.55+vV.y*mix(c,vec3(1),.6)*f*1.3; float al=(.18+.5*f)*dim; o=vec4(g*dim,al); }
}`;
  const CORE_F = V + NOISE + `
in vec3 vN,vP,vC,vO; in vec4 vV; out vec4 o; uniform vec3 uEye; uniform float uDay,uTime,uFoc,uNr;
void main(){ if(uNr>.5&&length(uEye-vP)<uFoc*.5)discard; vec3 N=normalize(vN),E=normalize(uEye-vP); float nv=clamp(dot(N,E),0.,1.),a=vV.x*(1.-vV.w); float n=fbm(vO*2.6+vec3(0,uTime*.25,0));
 if(uDay>.5){ vec3 c=mix(vec3(.80,.83,.88),vC*.8,clamp(a*1.2,0.,1.)); c*=.72+.4*nv; float al=min(1.,vV.z*1.2); o=vec4(c*al,al); }
 else{ vec3 cold=vC*.10*(.5+n)+.012,hot=mix(vC,vec3(1.,.93,.80),.30+.5*nv)*(.55+1.5*n); vec3 c=mix(cold,hot*1.7,smoothstep(0.,1.,a))*(.35+.65*nv); float al=min(1.,vV.z*1.2); o=vec4(c*al,al); }
}`;

  /* ---------- tiles: the pixels of the picture and the bars of the answer ---------- */
  const TILE_V = V + `
in vec3 aN,aU; in vec4 aP; in vec3 aS,aCol; in vec4 aV; uniform mat4 uVP; out vec3 vN,vP,vC,vU,vS; out vec4 vV;
void main(){ vec3 p=aP.xyz+aU*aS; vN=aN; vP=p; vC=aCol; vU=aU; vS=aS; vV=aV; gl_Position=aV.z<=.002||aS.x<=.0001?vec4(2,2,2,1):uVP*vec4(p,1.); }`;
  const TILE_F = V + `
in vec3 vN,vP,vC,vU,vS; in vec4 vV; out vec4 o; uniform vec3 uEye; uniform float uDay;
void main(){ vec3 E=normalize(uEye-vP),q=(1.-abs(vU))*vS; vec3 an=abs(vN); float e=an.x>.5?min(q.y,q.z):an.y>.5?min(q.x,q.z):min(q.x,q.y);
 float w=min(.09,.12*min(vS.y,vS.z)),edge=1.-smoothstep(w*.4,w,e),f=pow(1.-abs(dot(normalize(vN),E)),2.),a=vV.x*(1.-vV.w),lit=.75+.25*dot(vN,normalize(vec3(-.5,.8,.4)));
 if(uDay>.5){ vec3 c=mix(vec3(.97,.975,.985),vC*.75,a)*lit; c=mix(c,mix(vec3(.62,.67,.74),vC*.5,max(a*.5,vV.y)),edge); float al=(.62+.38*a+.2*edge)*vV.z; al=min(al,1.); o=vec4(c*al,al); }
 else{ vec3 c=vC*(.020+.05*f)*lit+mix(vC,vec3(1),.30*a)*a*(.40+.55*a)*(.8+.2*lit)+edge*mix(vC*.30,vec3(1.)*.9,max(a*.55,vV.y)); float al=(.42+.5*a)*vV.z; o=vec4(c*vV.z,al); }
}`;

  /* ---------- inside a neuron: the wall, the places where signals come in, the gate at the way out ---------- */
  const WALL_F = V + NOISE + `
in vec3 vN,vP,vC,vO; in vec4 vV; out vec4 o; uniform vec3 uEye; uniform float uDay,uTime,uIn;
void main(){ vec3 N=normalize(vN),E=normalize(uEye-vP); float nv=abs(dot(N,E)),n=fbm(vO*3.+uTime*.03),cell=abs(vn(vO*9.)-.5),v2=smoothstep(.07,0.,cell),v1=smoothstep(.05,0.,abs(vn(vO*4.+9.)-.5));
 float back=smoothstep(.25,-.5,vO.x),a=vV.x;
 if(uDay>.5){ vec3 c=mix(vec3(.985,.985,.99),vC,.10+.10*n)-(v1*.06+v2*.03); c=mix(c,vC*.7,pow(1.-nv,3.)*.3); float al=uIn*.93; o=vec4(c*al,al); }
 else{ vec3 c=vC*(.018+.055*n*n+.05*v1*(.5+a)+.018*v2)+vC*pow(1.-nv,3.)*.10+vC*a*.05*smoothstep(-.2,1.,vO.x); float al=uIn*.90; o=vec4(c*al,al); }
}`;
  const PORT_V = V + `
in vec2 aQ; in vec4 aP; in vec4 aV; uniform mat4 uVP; uniform vec3 uC; uniform float uIn; out vec2 vQ; out vec4 vV;   // aP: place on the wall, radius; aV: weight, signal, picked, square
void main(){ vec3 n=normalize(aP.xyz-uC),x=normalize(cross(vec3(0,1,0),n)),y=cross(n,x); vQ=aQ; vV=aV; gl_Position=uIn<=.01?vec4(2,2,2,1):uVP*vec4(aP.xyz-n*aP.w*.12+(x*aQ.x+y*aQ.y)*aP.w*1.7,1.); }`;
  const PORT_F = V + SIGN + `
in vec2 vQ; in vec4 vV; out vec4 o; uniform float uDay,uIn,uTime,uBack;
void main(){ vec2 q=vQ*1.7; float r=mix(length(q),pow(pow(abs(q.x),6.)+pow(abs(q.y),6.),1./6.),vV.w),k=abs(vV.x),s=abs(vV.y),aa=fwidth(r)*1.2; if(r>1.7)discard; vec3 c=hue(vV.x,0.);
 float fill=smoothstep(.86+aa,.86-aa,r),ring=smoothstep(.10+aa,.10,abs(r-.94)),glow=exp(-max(r-.9,0.)*4.5)*step(.9,r); float pk=vV.z*(.7+.3*sin(uTime*5.));
 float hatch=vV.x<0.?smoothstep(.30,.42,abs(fract((q.x+q.y)*1.35)-.5)*2.):1.;   // negative weights: hatched
 if(uDay>.5){ vec3 f=mix(vec3(.93,.94,.96),c,(.15+.85*k)*mix(.45,1.,hatch)); float a=max(fill,ring)*uIn; vec3 col=mix(f,mix(c*.6,vec3(.1),pk),ring*(.35+.65*max(s,pk))); a=max(a,glow*(s*.6+pk*.7)*uIn); o=vec4(col*a,a); }
 else{ vec3 col=c*fill*(.03+.42*k*k)*mix(.35,1.,hatch)+mix(c,vec3(1),.55*s)*fill*s*1.5+ring*mix(c*.35,vec3(1),max(s*.6,pk))*(.35+s)+glow*c*(s*1.1+pk); float a=max(fill,ring)*.75*uIn; o=vec4(col*uIn,a); }
}`;
  const GATE_V = V + `in vec2 aQ; uniform mat4 uVP; uniform vec3 uC; uniform float uR; out vec2 vQ; void main(){vQ=aQ*1.5; gl_Position=uVP*vec4(uC+vec3(0,aQ.y,aQ.x)*uR*1.5,1.);}`;
  const GATE_F = V + `
in vec2 vQ; out vec4 o; uniform float uDay,uOpen,uIn,uTime; uniform vec3 uCol;
void main(){ float r=length(vQ),th=atan(vQ.y,vQ.x),aa=fwidth(r)*1.3; if(r>1.5)discard; float ap=uOpen*.86;
 float tw=th+(1.-uOpen)*.9+r*1.1,bl=fract(tw*8./6.28318),edge=ap*(1.+.10*cos(tw*8.)); float blade=smoothstep(edge-aa,edge+aa,r)*smoothstep(.95+aa,.95-aa,r),seam=smoothstep(.07,.0,min(bl,1.-bl));
 float ring=smoothstep(.055+aa,.055,abs(r-1.)),glow=exp(-max(r-1.,0.)*7.)*step(1.,r)*uOpen,lip=smoothstep(.09,0.,abs(r-edge))*step(r,.96);
 if(uDay>.5){ float a=max(blade*.96,ring); vec3 c=mix(vec3(.80,.82,.86)-seam*.18+.08*bl,uCol*.7,ring); c=mix(c,uCol,lip*.8*step(.02,uOpen)); a=max(a,glow*.35); o=vec4(c*a,a)*uIn; }
 else{ vec3 c=blade*(vec3(.055,.062,.085)*(1.+bl)+uCol*.10*bl-seam*.03)+ring*mix(vec3(.35),uCol*1.5,uOpen)+lip*uCol*1.6*step(.02,uOpen)+glow*uCol*.8; float a=max(blade*.97,ring); o=vec4(max(c,0.),a)*uIn; }
}`;

  /* ---------- sky, dust, light that spills over (bloom), and the final picture ---------- */
  const FULL_V = V + `out vec2 vU; void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);vU=p;gl_Position=vec4(p*2.-1.,.99999,1.);}`;
  const SKYBAKE_F = V + NOISE + `
in vec2 vU; out vec4 o; uniform float uDay;
void main(){ float th=(vU.x-.5)*6.28318,ph=(vU.y-.5)*3.14159; vec3 d=vec3(cos(ph)*cos(th),sin(ph),cos(ph)*sin(th));
 float w=fbm(d*2.2+fbm(d*3.1)*1.5),v=fbm(d*3.4+9.),m=smoothstep(.42,.80,w);
 float fil=pow(1.-abs(fbm(d*2.6+w*1.4)-.5)*2.,9.); vec3 night=vec3(.006,.009,.024)+vec3(.060,.026,.150)*m*(.5+w)+vec3(.0,.075,.115)*smoothstep(.42,.80,v)*(.25+.75*m)+vec3(.20,.022,.060)*pow(smoothstep(.45,.85,fbm(d*1.7+4.)),2.)+vec3(.07,.09,.16)*fil*m;
 float star=0.; for(int i=0;i<2;i++){vec3 q=d*(90.+float(i)*70.),c=floor(q);float h=h31(c+float(i)*17.);vec3 f=fract(q)-.5-(vec3(h31(c+3.),h31(c+5.),h31(c+7.))-.5)*.6;star+=step(.985,h)*smoothstep(.16,.0,length(f))*(h-.985)*60.;}
 night+=star*mix(vec3(.65,.80,1.),vec3(1.,.82,.62),step(.6,h31(floor(d*90.)+2.)))*.9;
 vec3 day=mix(vec3(.905,.925,.955),vec3(.985,.988,.995),smoothstep(-.7,.8,d.y))+(w-.5)*.035; o=vec4(mix(night,day,uDay),1.); }`;
  const SKY_F = V + `in vec2 vU; out vec4 o; uniform sampler2D uS; uniform mat3 uR; uniform vec4 uF; uniform float uGain;
void main(){ vec2 n=vU*2.-1.; vec3 d=normalize(uR*vec3((n.x+uF.z)*uF.x,(n.y+uF.w)*uF.y,-1.)); o=vec4(texture(uS,vec2(atan(d.z,d.x)/6.28318+.5,asin(clamp(d.y,-1.,1.))/3.14159+.5)).rgb*uGain,1.); }`;
  const DUST_V = V + `in vec2 aQ; in vec3 aD; uniform mat4 uVP; uniform vec3 uEye,uVel; uniform vec2 uRes; uniform float uTime,uBox; out float vA; out vec2 vQ;
void main(){ vec3 p=aD*uBox+vec3(uTime*.06,uTime*.02,0.); p=mod(p-uEye+uBox*.5,uBox)-uBox*.5; float d=length(p); p+=uEye; vec4 a=uVP*vec4(p,1.),b=uVP*vec4(p-uVel,1.); if(a.w<.05||b.w<.05){gl_Position=vec4(2,2,2,1);return;}
 vec2 sa=a.xy/a.w*uRes,sb=b.xy/b.w*uRes,dr=sa-sb; float L=length(dr),r=clamp(uRes.y*uBox*.0011/max(d,.001),.8,uRes.y*.006); dr=L>.01?dr/L:vec2(1,0); vec2 n=vec2(-dr.y,dr.x),q=mix(sb-dr*r,sa+dr*r,aQ.x*.5+.5)+n*aQ.y*r;
 vQ=aQ; vA=smoothstep(uBox*.5,uBox*.25,d)*smoothstep(uBox*.004,uBox*.03,d)*(1.+min(L/uRes.y*8.,1.6))*(r*2./(r*2.+L*.35)); gl_Position=vec4(q/uRes*a.w,a.z,a.w); }`;
  const DUST_F = V + `in float vA; in vec2 vQ; out vec4 o; uniform float uDay,uGain; void main(){ float a=exp(-vQ.y*vQ.y*3.)*smoothstep(1.,.6,abs(vQ.x))*vA*uGain; o=uDay>.5?vec4(vec3(.55,.62,.72)*a*.35,a*.35):vec4(vec3(.45,.62,1.)*a*.5,0.); }`;

  /* ---------- a thin ring of light around every layer ---------- */
  const RING_V = V + `in vec2 aQ; in vec4 aP; in vec4 aCol; uniform mat4 uVP; uniform vec3 uEye; out vec2 vQ; out vec4 vC; flat out float vR; void main(){ vQ=aQ*1.08; vC=aCol; vR=aP.w; vec3 p=aP.xyz+vec3(0,aQ.y,aQ.x)*aP.w*1.08; gl_Position=aCol.a<=.003?vec4(2,2,2,1):uVP*vec4(p,1.); }`;
  const RING_F = V + `in vec2 vQ; in vec4 vC; flat in float vR; out vec4 o; uniform float uDay,uTime; const float PI2=6.28318;
void main(){ float r=length(vQ),th=atan(vQ.y,vQ.x),aa=fwidth(r)*1.2; if(r>1.08)discard; float a1=th+uTime*.05,a2=th-uTime*.08;
 float l1=smoothstep(.0016+aa,.0016,abs(r-1.)),arc=smoothstep(.0045+aa,.0045,abs(r-1.028))*smoothstep(.02,.03,abs(fract(a1/PI2*3.)-.5)-.22),tk=smoothstep(.06,.03,abs(fract(a2/PI2*72.)-.5))*smoothstep(.965-aa,.965,r)*smoothstep(.985+aa,.985,r);
 float sweep=pow(fract(a1/PI2),6.)*smoothstep(1.,.2,1.-r)*.045,glow=exp(-abs(r-1.)*42.)*.10; float a=(l1*.75+arc*.9+tk*.55+glow+sweep*step(r,1.))*vC.a;
 o=uDay>.5?vec4(vC.rgb*.75*a*.8,a*.8):vec4(vC.rgb*a*1.1,0.); }`;

  /* ---------- the tunnel: one link seen from inside, with the ring in the middle where the weight multiplies the signal ---------- */
  const TUBE_V = V + `
in vec2 aC; uniform vec3 uA,uB; uniform float uBow,uRad,uTime; uniform mat4 uVP; out vec3 vP,vN; out vec2 vT; out float vL;
vec3 bez(float t){float u=1.-t;vec3 k=vec3(uBow,0,0);return u*u*u*uA+3.*u*u*t*(uA+k)+3.*u*t*t*(uB-k)+t*t*t*uB;}
void main(){ float t=aC.x,th=aC.y*6.28318; vec3 p=bez(t),T=normalize(bez(min(t+.01,1.))-bez(max(t-.01,0.))),x=normalize(cross(T,vec3(0,1,0))),y=cross(x,T),n=x*cos(th)+y*sin(th);
 float L=length(uB-uA),r=uRad*(1.+.05*sin(t*L*2.6)+.55*exp(-pow((t-.5)*L*.8,2.))-.15*smoothstep(.9,1.,t)); vP=p+n*r; vN=n; vT=vec2(t,aC.y); vL=t*L; gl_Position=uVP*vec4(vP,1.); }`;
  const TUBE_F = V + NOISE + SIGN + `
in vec3 vP,vN; in vec2 vT; in float vL; out vec4 o; uniform vec3 uEye,uW,uC1; uniform float uDay,uTime,uIn;   // uW: signal 0..1, weight -1..1, product -1..1
void main(){ float d=length(uEye-vP),aft=smoothstep(.495,.505,vT.x),nv=abs(dot(normalize(vN),(uEye-vP)/d)); vec3 c=mix(uC1,hue(uW.y,0.),aft); float amp=mix(.15+.85*uW.x,.15+.85*abs(uW.z),aft);
 float neg=uW.y<0.?aft:0.,brk=mix(1.,smoothstep(.30,.42,abs(fract(vT.y*10.)-.5)*2.),neg);
 float q=fract(vL*.55),aa=fwidth(vL*.55),ring=smoothstep(.035+aa,.02,min(q,1.-q))*brk,fil=smoothstep(.10,.0,abs(fract(vT.y*14.+.35*sin(vL*.35+vT.y*6.28318)+vL*.03)-.5))*.5;
 float head=fract(vL/9.-uTime*1.15),pulse=exp(-(1.-head)*5.5)*amp; float n=fbm(vec3(vL*.6-uTime*.8,cos(vT.y*6.28318)*1.5,sin(vT.y*6.28318)*1.5));
 float gate=exp(-pow((vT.x-.5)*90.,2.)),far=1./(1.+d*d*.012),nr=smoothstep(.05,.6,d);
 if(uDay>.5){ float a=clamp(ring*.75+fil*.35+pulse*.5+gate*.95+.16+.3*(1.-nv),0.,1.)*uIn*nr; o=vec4(mix(c,vec3(1),.25*n)*a,a); }
 else{ vec3 g=c*(.045+.16*n*n+ring*(.8+1.9*amp)+fil*(.10+.55*amp)+pulse*(.22+.9*n*n))+mix(c,vec3(1),.5)*(pulse*pulse*.35)+gate*mix(c,vec3(1),.35)*2.3; o=vec4(g*far*uIn*nr,(.30+.3*n)*uIn*nr); }
}`;

  /* ---------- motes: fine dust drawn from the wall of a neuron to its sum ---------- */
  const MOTE_V = V + `in vec3 aD; uniform mat4 uVP; uniform vec3 uEye,uC,uTo; uniform float uTime,uR,uH,uIn; out float vA;
void main(){ float t=fract(aD.x*7.3+uTime*(.05+.09*aD.y)),u=aD.z*6.28318,v=acos(1.-1.25*aD.y); vec3 w=vec3(-cos(v),sin(v)*cos(u),sin(v)*sin(u))*uR*.94; float e=t*t*(3.-2.*t),an=(1.-e)*2.2+t*2.; vec3 p=mix(w,uTo,e); float c=cos(an),s=sin(an); vec3 q=p-uTo; p=uTo+vec3(q.x,c*q.y-s*q.z,s*q.y+c*q.z)*mix(1.,.55,sin(t*3.14159));
 p+=uC; float d=length(p-uEye); gl_Position=uVP*vec4(p,1.); vA=smoothstep(0.,.15,t)*smoothstep(1.,.8,t)*uIn*smoothstep(.02*uR,.12*uR,d); gl_PointSize=clamp(uH*uR*.0045/max(d,.001),1.,uH*.014); }`;
  const MOTE_F = V + `in float vA; out vec4 o; uniform float uDay; uniform vec3 uCol; void main(){ float r=length(gl_PointCoord-.5)*2.,a=exp(-r*r*3.5)*vA; o=uDay>.5?vec4(uCol*.7*a*.5,a*.5):vec4(mix(uCol,vec3(1),.25)*a*.55,0.); }`;
  const DOWN_F = V + `in vec2 vU; out vec4 o; uniform sampler2D uS; uniform vec2 uD; uniform float uCut;
void main(){ vec3 c=texture(uS,vU).rgb*4.; c+=texture(uS,vU+uD*vec2(1,1)).rgb+texture(uS,vU+uD*vec2(-1,1)).rgb+texture(uS,vU+uD*vec2(1,-1)).rgb+texture(uS,vU-uD).rgb; c/=8.;
 if(uCut>0.){float m=max(c.r,max(c.g,c.b));c*=smoothstep(uCut*.4,uCut*1.6,m);c=min(c,vec3(6.));} o=vec4(c,1.); }`;
  const UP_F = V + `in vec2 vU; out vec4 o; uniform sampler2D uS; uniform vec2 uD; uniform float uAmt;
void main(){ vec3 c=(texture(uS,vU+uD*vec2(2,0)).rgb+texture(uS,vU-uD*vec2(2,0)).rgb+texture(uS,vU+uD*vec2(0,2)).rgb+texture(uS,vU-uD*vec2(0,2)).rgb)+2.*(texture(uS,vU+uD).rgb+texture(uS,vU-uD).rgb+texture(uS,vU+uD*vec2(1,-1)).rgb+texture(uS,vU+uD*vec2(-1,1)).rgb); o=vec4(c/12.*uAmt,1.); }`;
  const OUT_F = V + `in vec2 vU; out vec4 o; uniform sampler2D uS,uB,uL; uniform float uDay,uBloom,uTime,uCut,uAber; uniform vec2 uAsp;
void main(){ vec2 q=vU-.5; float r2=dot(q*uAsp,q*uAsp); vec2 ab=q*r2*uAber; vec3 c=vec3(texture(uS,vU+ab).r,texture(uS,vU).g,texture(uS,vU-ab).b);
 if(uDay<.5){ c+=texture(uB,vU).rgb*uBloom; vec3 L=(texture(uL,vec2(.5)).rgb*2.+texture(uL,vec2(.3,.5)).rgb+texture(uL,vec2(.7,.5)).rgb+texture(uL,vec2(.5,.25)).rgb+texture(uL,vec2(.5,.75)).rgb)/6.; c*=1.45/(1.+2.4*max(L.r,max(L.g,L.b)));
  float m=max(c.r,max(c.g,c.b))+1e-4,t=1.-exp(-m*1.15); c=c/m*t; c=mix(c,vec3(t),smoothstep(1.1,5.,m)*.72); c*=1.-.55*smoothstep(.10,.75,r2); }
 else c*=1.-.10*smoothstep(.15,.8,r2);
 c+=(fract(sin(dot(gl_FragCoord.xy,vec2(12.9898,78.233))+uTime)*43758.5453)-.5)*(uDay>.5?.006:.014); c*=1.-uCut; o=vec4(c,1.); }`;

  /* ---------- for a headset: the glow of a bright neuron as a soft disc behind it, and the night's tone curve inside every shader ----------
     The flat picture gets both from its last passes; a headset gets the scene straight into its own framebuffer, which is much cheaper. */
  const HALO_V = V + `in vec2 aQ; in vec4 aP; in vec3 aCol; in vec4 aV; uniform mat4 uVP; uniform vec3 uX,uY,uEye; uniform float uFog; out vec2 vQ; out vec3 vC;
void main(){ float a=min(aV.x,1.1)*(1.-aV.w)*aV.z,d=length(uEye-aP.xyz); vQ=aQ; vC=mix(aCol,vec3(1.),.25)*a*a*smoothstep(aP.w*1.2,aP.w*3.,d)/(1.+d*d/(uFog*uFog)); gl_Position=a<.12?vec4(2,2,2,1):uVP*vec4(aP.xyz+(uX*aQ.x+uY*aQ.y)*aP.w*3.,1.); }`;
  const HALO_F = V + `in vec2 vQ; in vec3 vC; out vec4 o; void main(){ float r=length(vQ); o=vec4(vC*(exp(-r*r*7.)*.55+exp(-r*r*22.)*.35)*smoothstep(1.,.7,r),0.); }`;
  // fs with a last step: what is bright bends toward white instead of being cut off, as in OUT_F. grain hides the steps between dark colors
  const toned = (fs, grain) => fs.replace(/void main\(\)\s*\{/, 'uniform float uTone; void scene(){') + `\nvoid main(){ scene(); if(uTone>0.){ float m=max(o.r,max(o.g,o.b))+1e-5,t=1.-exp(-m*uTone); o.rgb=mix(o.rgb/m*t,vec3(t),smoothstep(1.1,5.,m)*.5)${grain ? '+(fract(sin(dot(gl_FragCoord.xy,vec2(12.9898,78.233)))*43758.5453)-.5)*.008' : ''}; } }`;

  /* ---------- small matrices (columns first, as WebGL wants them) ---------- */
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], crs = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const nrm = a => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }, dt = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  function mul(a, b) { const o = new Float32Array(16); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3]; return o; }

  function icosphere(n) {
    const t = (1 + Math.sqrt(5)) / 2; let P = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]].map(nrm);
    let F = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
    for (let k = 0; k < n; k++) { const mid = {}, G = [], m = (a, b) => { const q = a < b ? a + '_' + b : b + '_' + a; if (mid[q] == null) { mid[q] = P.length; P.push(nrm([P[a][0] + P[b][0], P[a][1] + P[b][1], P[a][2] + P[b][2]])); } return mid[q]; }; F.forEach(([a, b, c]) => { const x = m(a, b), y = m(b, c), z = m(c, a); G.push([a, x, z], [b, y, x], [c, z, y], [x, y, z]); }); F = G; }
    return { v: new Float32Array(P.flat()), i: new Uint16Array(F.flat()) };
  }
  function cube() {
    const v = [], q = []; [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]].forEach((n, k) => { const u = n[0] ? [0, 1, 0] : [1, 0, 0], w = crs(n, u); [[-1, -1], [1, -1], [1, 1], [-1, 1]].forEach(([a, b]) => v.push(...n, ...n.map((x, i) => x + a * u[i] + b * w[i]))); q.push(4 * k, 4 * k + 1, 4 * k + 2, 4 * k, 4 * k + 2, 4 * k + 3); });
    return { v: new Float32Array(v), i: new Uint16Array(q) };
  }

  function create(canvas, opt) {
    opt = opt || {};
    const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, depth: false, stencil: false, powerPreference: 'high-performance', preserveDrawingBuffer: !!opt.keep });
    if (!gl) return null;
    const hdr = !!(gl.getExtension('EXT_color_buffer_float') || gl.getExtension('EXT_color_buffer_half_float'));
    gl.getExtension('OES_texture_float_linear');
    const FMT = hdr ? gl.RGBA16F : gl.RGBA8, TYPE = hdr ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE;
    const msMax = Math.max(0, ...(gl.getInternalformatParameter(gl.RENDERBUFFER, FMT, gl.SAMPLES) || [0])), MS = Math.min(4, msMax);

    /* programs */
    // like: another program whose vertex arrays this one should be able to use (same names at the same places)
    function prog(vs, fs, like) {
      const p = gl.createProgram(), sh = (t, s) => { const h = gl.createShader(t); gl.shaderSource(h, s); gl.compileShader(h); if (!gl.getShaderParameter(h, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error('shader: ' + gl.getShaderInfoLog(h) + '\n' + s.slice(0, 200)); gl.attachShader(p, h); };
      sh(gl.VERTEX_SHADER, vs); sh(gl.FRAGMENT_SHADER, fs); if (like) for (let i = 0, n = gl.getProgramParameter(like.p, gl.ACTIVE_ATTRIBUTES) || 0; i < n; i++) { const q = gl.getActiveAttrib(like.p, i).name, a = like.a(q); if (a >= 0) gl.bindAttribLocation(p, a, q); } gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS) && !gl.isContextLost()) throw new Error('link: ' + gl.getProgramInfoLog(p));
      const u = {}, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS) || 0; for (let i = 0; i < n; i++) { const q = gl.getActiveUniform(p, i); u[q.name.replace('[0]', '')] = [gl.getUniformLocation(p, q.name), q.size > 1 ? 'arr' : q.type]; }
      const a = s => gl.getAttribLocation(p, s);
      return { p, a, use() { gl.useProgram(p); return this; }, set(o) { for (const k in o) { const q = u[k]; if (!q) continue; const v = o[k]; switch (q[1]) { case 'arr': gl.uniform1fv(q[0], v); break; case gl.FLOAT: gl.uniform1f(q[0], v); break; case gl.FLOAT_VEC2: gl.uniform2f(q[0], v[0], v[1]); break; case gl.FLOAT_VEC3: gl.uniform3f(q[0], v[0], v[1], v[2]); break; case gl.FLOAT_VEC4: gl.uniform4f(q[0], v[0], v[1], v[2], v[3]); break; case gl.FLOAT_MAT3: gl.uniformMatrix3fv(q[0], false, v); break; case gl.FLOAT_MAT4: gl.uniformMatrix4fv(q[0], false, v); break; default: gl.uniform1i(q[0], v); } } return this; } };
    }
    // X: the headset's programs, made when first needed. E.gen counts the graphics contexts: a guest makes its own things again when it changes
    const E = { gl, hdr, ms: MS, balls: null, tiles: null, links: null, lost: false, gen: 0, kit: { prog, buf, vao } };
    let P = {}, X = null, B = {}, T = null, sky = {}, W = 0, H = 0, sets = {}, inn = null;
    function buf(data, kind, use) { const b = gl.createBuffer(); gl.bindBuffer(kind || gl.ARRAY_BUFFER, b); gl.bufferData(kind || gl.ARRAY_BUFFER, data, use || gl.STATIC_DRAW); return b; }
    // a vertex array: per vertex [name, buffer, size, stride, offset], per instance the same in the second list
    function vao(pr, verts, insts, index) {
      const v = gl.createVertexArray(); gl.bindVertexArray(v);
      const put = (L, div) => L.forEach(([n, b, size, stride, off]) => { const a = pr.a(n); if (a < 0) return; gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.enableVertexAttribArray(a); gl.vertexAttribPointer(a, size, gl.FLOAT, false, (stride || 0) * 4, (off || 0) * 4); gl.vertexAttribDivisor(a, div); });
      put(verts, 0); put(insts || [], 1); if (index) gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, index);
      gl.bindVertexArray(null); return v;
    }
    const SEG = 28, NOWAVE = [-1, -1, -1, -1, -1, -1];
    function init() {
      ['EXT_color_buffer_float', 'EXT_color_buffer_half_float', 'OES_texture_float_linear'].forEach(e => gl.getExtension(e));   // a context that comes back has forgotten them
      P = { link: prog(LINK_V, LINK_F), dot: prog(DOT_V, DOT_F), skin: prog(BALL_V, SKIN_F), core: prog(BALL_V, CORE_F), wall: prog(BALL_V, WALL_F), tile: prog(TILE_V, TILE_F), port: prog(PORT_V, PORT_F), gate: prog(GATE_V, GATE_F), bake: prog(FULL_V, SKYBAKE_F), sky: prog(FULL_V, SKY_F), dust: prog(DUST_V, DUST_F), tube: prog(TUBE_V, TUBE_F), mote: prog(MOTE_V, MOTE_F), ring: prog(RING_V, RING_F), down: prog(FULL_V, DOWN_F), up: prog(FULL_V, UP_F), out: prog(FULL_V, OUT_F) }; P.linkY = prog(upward(LINK_V), LINK_F, P.link); P.dotY = prog(upward(DOT_V), DOT_F, P.dot);
      const strip = []; for (let i = 0; i <= SEG; i++) strip.push(i / SEG, -1, i / SEG, 1);
      const s3 = icosphere(3), s5 = icosphere(4), cb = cube(), dust = new Float32Array(2600 * 3); let q = 7; for (let i = 0; i < dust.length; i++) { q = (q * 16807) % 2147483647; dust[i] = q / 2147483647; }
      B = { strip: buf(new Float32Array(strip)), quad: buf(new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1])), s3: buf(s3.v), s3i: buf(s3.i, gl.ELEMENT_ARRAY_BUFFER), n3: s3.i.length, s5: buf(s5.v), s5i: buf(s5.i, gl.ELEMENT_ARRAY_BUFFER), n5: s5.i.length, cb: buf(cb.v), cbi: buf(cb.i, gl.ELEMENT_ARRAY_BUFFER), dust: buf(dust), nd: dust.length / 3 };
      const TN = 180, TM = 28, tv = [], ti = []; for (let i = 0; i <= TN; i++) for (let j = 0; j <= TM; j++) tv.push(i / TN, j / TM); for (let i = 0; i < TN; i++) for (let j = 0; j < TM; j++) { const a = i * (TM + 1) + j, b = a + TM + 1; ti.push(a, b, a + 1, a + 1, b, b + 1); }
      B.tube = buf(new Float32Array(tv)); B.tubei = buf(new Uint16Array(ti), gl.ELEMENT_ARRAY_BUFFER); B.nTube = ti.length; B.vTube = vao(P.tube, [['aC', B.tube, 2]], [], B.tubei); B.vMote = vao(P.mote, [['aD', B.dust, 3]]);
      B.vDust = vao(P.dust, [['aQ', B.quad, 2]], [['aD', B.dust, 3]]); B.none = gl.createVertexArray(); B.vGate = vao(P.gate, [['aQ', B.quad, 2]]);
      sky = {}; T = null; W = H = 0; X = null; E.gen++;
    }
    function initViews() {
      const t = (vs, fs, like, grain) => prog(vs, toned(fs, grain), like);
      X = { link: t(LINK_V, LINK_F, P.link), dot: t(DOT_V, DOT_F, P.dot), skin: t(BALL_V, SKIN_F, P.skin), core: t(BALL_V, CORE_F, P.core), wall: t(BALL_V, WALL_F, P.wall, 1), tile: t(TILE_V, TILE_F, P.tile), port: t(PORT_V, PORT_F, P.port), gate: t(GATE_V, GATE_F, P.gate), sky: t(FULL_V, SKY_F, null, 1), dust: t(DUST_V, DUST_F, P.dust), mote: t(MOTE_V, MOTE_F, P.mote), ring: t(RING_V, RING_F, P.ring), halo: t(HALO_V, HALO_F) };
      const s2 = icosphere(2); B.s2 = buf(s2.v); B.s2i = buf(s2.i, gl.ELEMENT_ARRAY_BUFFER); B.n2 = s2.i.length;
    }
    E.prepare = () => { if (!gl.isContextLost() && !X) initViews(); };   // before the first picture in a headset, so that it does not have to wait
    // A headset draws everything twice, 72 times a second and often on the chip of a phone. So: rounder balls only for the nearest neurons,
    // and only the links that can be seen, copied into a short list whenever the links change
    function lean() {
      const o = scene.links, D = E.links, n = sets.nb, near = Math.min(24, n); let v = sets.vr;
      if (!v) {
        const bi = k => [['aP', sets.bs, 4, 7, k * 7], ['aCol', sets.bs, 3, 7, 4 + k * 7], ['aV', sets.bd, 4, 4, k * 4]];
        v = sets.vr = { near, halo: vao(X.halo, [['aQ', B.quad, 2]], bi(0)), far: vao(P.skin, [['aN', B.s2, 3]], bi(0), B.s2i), close: vao(P.skin, [['aN', B.s3, 3]], bi(n - near), B.s3i), core: vao(P.core, [['aN', B.s2, 3]], bi(0), B.s2i), lk: linkSet(o), old: true };
        v.st = new Float32Array(o.length * 10); v.full = new Float32Array(o.length * 10); o.forEach((k, i) => v.full.set([...k.a, ...k.b, k.bow, k.w, k.seed, k.gap || 0], i * 10));
      }
      if (!v.old && !sets.pushed) return; v.old = sets.pushed = false; let m = 0;
      for (let i = 0; i < o.length; i++) if (D[i * 4 + 2] > 0) { for (let q = 0; q < 10; q++) v.st[m * 10 + q] = v.full[i * 10 + q]; for (let q = 0; q < 4; q++) v.lk.dyn[m * 4 + q] = D[i * 4 + q]; m++; }
      v.lk.n = m; if (!m) return;
      gl.bindBuffer(gl.ARRAY_BUFFER, v.lk.s); gl.bufferSubData(gl.ARRAY_BUFFER, 0, v.st, 0, m * 10); gl.bindBuffer(gl.ARRAY_BUFFER, v.lk.d); gl.bufferSubData(gl.ARRAY_BUFFER, 0, v.lk.dyn, 0, m * 4);
    }
    function bake(day) {   // the sky is worked out once into a picture and only looked up afterwards
      const w = 2048, h = 1024, t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t); gl.texStorage2D(gl.TEXTURE_2D, 1, FMT, w, h);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      const f = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
      gl.viewport(0, 0, w, h); gl.disable(gl.BLEND); gl.disable(gl.DEPTH_TEST); P.bake.use().set({ uDay: day }); gl.bindVertexArray(B.none); gl.drawArrays(gl.TRIANGLES, 0, 3); gl.deleteFramebuffer(f); return t;
    }
    function targets(w, h) {
      if (T) { [T.fb, T.res, ...T.lv.map(l => l.f)].forEach(f => gl.deleteFramebuffer(f)); [T.tex, ...T.lv.map(l => l.t)].forEach(t => gl.deleteTexture(t)); [T.col, T.dep].forEach(r => r && gl.deleteRenderbuffer(r)); }
      const tex = (w, h) => { const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t); gl.texStorage2D(gl.TEXTURE_2D, 1, FMT, w, h); [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]].forEach(([a, b]) => gl.texParameteri(gl.TEXTURE_2D, a, b)); const f = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0); return { t, f, w, h }; };
      const A = tex(w, h), fb = gl.createFramebuffer(), rb = (fmt) => { const r = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, r); if (MS) gl.renderbufferStorageMultisample(gl.RENDERBUFFER, MS, fmt, w, h); else gl.renderbufferStorage(gl.RENDERBUFFER, fmt, w, h); return r; };
      const col = MS ? rb(FMT) : null, dep = rb(gl.DEPTH_COMPONENT24); gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      if (MS) gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, col); else gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, A.t, 0);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, dep);
      const lv = []; let a = w, b = h; for (let i = 0; i < 6 && Math.min(a, b) > 12; i++) { a = Math.max(1, a >> 1); b = Math.max(1, b >> 1); lv.push(tex(a, b)); }
      T = { fb, res: A.f, tex: A.t, col, dep, lv }; W = w; H = h;
    }

    /* ---------- the scene ---------- */
    function linkSet(L) {   // { n, dyn, vao… } for a list of links
      const st = new Float32Array(L.length * 10), dyn = new Float32Array(L.length * 4);
      L.forEach((k, i) => st.set([...k.a, ...k.b, k.bow, k.w, k.seed, k.gap || 0], i * 10));
      const s = buf(st), d = buf(dyn, 0, gl.DYNAMIC_DRAW), ins = [['aA', s, 3, 10, 0], ['aB', s, 3, 10, 3], ['aT', s, 4, 10, 6], ['aV', d, 4]];
      return { n: L.length, dyn, d, s, vL: vao(P.link, [['aC', B.strip, 2]], ins), vD: vao(P.dot, [['aQ', B.quad, 2]], ins) };
    }
    const freeLinks = S => { if (!S) return; gl.deleteBuffer(S.s); gl.deleteBuffer(S.d); gl.deleteVertexArray(S.vL); gl.deleteVertexArray(S.vD); };
    let scene = null;
    E.build = o => {
      scene = o; if (gl.isContextLost()) return;
      if (sets.links) freeLinks(sets.links); if (sets.vr) { freeLinks(sets.vr.lk); ['halo', 'far', 'close', 'core'].forEach(k => gl.deleteVertexArray(sets.vr[k])); } if (sets.b) ['bs', 'bd', 'ts', 'td'].forEach(k => gl.deleteBuffer(sets[k]));
      const bs = new Float32Array(o.balls.length * 7), ts = new Float32Array(o.tiles.length * 10);
      o.balls.forEach((b, i) => bs.set([b.x, b.y, b.z, b.r, ...b.c], i * 7)); o.tiles.forEach((b, i) => ts.set([b.x, b.y, b.z, 1, b.sx, b.sy, b.sz, ...b.c], i * 10));
      sets = { b: 1, bs: buf(bs, 0, gl.DYNAMIC_DRAW), bd: buf(new Float32Array(o.balls.length * 4), 0, gl.DYNAMIC_DRAW), ts: buf(ts, 0, gl.DYNAMIC_DRAW), td: buf(new Float32Array(o.tiles.length * 4), 0, gl.DYNAMIC_DRAW), links: linkSet(o.links), nb: o.balls.length, nt: o.tiles.length, tsA: ts, bsA: bs, ord: o.balls.map((_, i) => i), bs2: new Float32Array(bs.length), bd2: new Float32Array(o.balls.length * 4) };
      const bi = [['aP', sets.bs, 4, 7, 0], ['aCol', sets.bs, 3, 7, 4], ['aV', sets.bd, 4]], ti = [['aP', sets.ts, 4, 10, 0], ['aS', sets.ts, 3, 10, 4], ['aCol', sets.ts, 3, 10, 7], ['aV', sets.td, 4]];
      const R = o.rings || [], rs = new Float32Array(R.length * 4); R.forEach((q, i) => rs.set([q.x, 0, 0, q.r], i * 4)); if (sets.nr != null) gl.deleteBuffer(sets.rs); sets.rs = buf(rs); sets.rd = buf(new Float32Array(R.length * 4), 0, gl.DYNAMIC_DRAW); sets.nr = R.length; E.rings = new Float32Array(R.length * 4); R.forEach((q, i) => E.rings.set([...q.c, 1], i * 4));
      sets.vR = vao(P.ring, [['aQ', B.quad, 2]], [['aP', sets.rs, 4], ['aCol', sets.rd, 4]]);
      sets.vS = vao(P.skin, [['aN', B.s3, 3]], bi, B.s3i); sets.vC = vao(P.core, [['aN', B.s3, 3]], bi, B.s3i); sets.vT = vao(P.tile, [['aN', B.cb, 3, 6, 0], ['aU', B.cb, 3, 6, 3]], ti, B.cbi);
      E.balls = E.balls && E.balls.length === o.balls.length * 4 ? E.balls : new Float32Array(o.balls.length * 4); E.tiles = E.tiles && E.tiles.length === o.tiles.length * 4 ? E.tiles : new Float32Array(o.tiles.length * 4);
      const old = E.links; E.links = sets.links.dyn; if (old && old.length === E.links.length) E.links.set(old);
      E.push(); if (innDef) E.inner(innDef);
    };
    E.bar = (i, x, sx, y, sy) => { const a = sets.tsA, o = i * 10; if (x != null) { a[o] = x; a[o + 4] = sx; } if (y != null) { a[o + 1] = y; a[o + 5] = sy; } sets.barDirty = true; };   // a tile that changes its length, along x or upward
    E.push = () => { if (gl.isContextLost() || !sets.links) return; sets.pushed = true; gl.bindBuffer(gl.ARRAY_BUFFER, sets.links.d); gl.bufferSubData(gl.ARRAY_BUFFER, 0, E.links); };

    /* the inside of one neuron: { c: [x, y, z], r, col, streams: links, ports: [{ p: [x, y, z], r, sq }], wires: links, bead, gate }.
       E.inS / E.inW / E.inP hold the changing rows of streams, wires (neon lines) and ports */
    let innDef = null;
    E.innerDef = () => (inn ? innDef : null);
    E.inner = o => {
      if (inn) { freeLinks(inn.S); freeLinks(inn.W); gl.deleteBuffer(inn.ps); gl.deleteBuffer(inn.pd); gl.deleteBuffer(inn.one); gl.deleteBuffer(inn.oneD); gl.deleteBuffer(inn.bd); gl.deleteBuffer(inn.bdD); inn = null; }
      innDef = o; if (!o || gl.isContextLost()) return;
      const ps = new Float32Array(o.ports.length * 4); o.ports.forEach((p, i) => ps.set([...p.p, p.r], i * 4));
      inn = { S: linkSet(o.streams), W: linkSet(o.wires), ps: buf(ps), pd: buf(new Float32Array(o.ports.length * 4), 0, gl.DYNAMIC_DRAW), np: o.ports.length };
      inn.vP = vao(P.port, [['aQ', B.quad, 2]], [['aP', inn.ps, 4], ['aV', inn.pd, 4]]);
      inn.one = buf(new Float32Array([...o.c, o.r, ...o.col])); inn.oneD = buf(new Float32Array(4), 0, gl.DYNAMIC_DRAW);
      inn.vW = vao(P.wall, [['aN', B.s5, 3]], [['aP', inn.one, 4, 7, 0], ['aCol', inn.one, 3, 7, 4], ['aV', inn.oneD, 4]], B.s5i);
      inn.vSk = vao(P.skin, [['aN', B.s5, 3]], [['aP', inn.one, 4, 7, 0], ['aCol', inn.one, 3, 7, 4], ['aV', inn.oneD, 4]], B.s5i);
      inn.bd = buf(new Float32Array(o.beads * 7), 0, gl.DYNAMIC_DRAW); inn.bdD = buf(new Float32Array(o.beads * 4), 0, gl.DYNAMIC_DRAW); inn.nb = o.beads;
      inn.vB = vao(P.core, [['aN', B.s3, 3]], [['aP', inn.bd, 4, 7, 0], ['aCol', inn.bd, 3, 7, 4], ['aV', inn.bdD, 4]], B.s3i);
      E.inS = inn.S.dyn; E.inW = inn.W.dyn; E.inP = new Float32Array(o.ports.length * 4); E.inB = new Float32Array(o.beads * 7); E.inBv = new Float32Array(o.beads * 4);
    };
    // new places for the neon lines or the streams, same number of them
    E.innerPlace = (which, L) => { if (!inn) return; const S = inn[which], st = new Float32Array(L.length * 10); L.forEach((k, i) => st.set([...k.a, ...k.b, k.bow, k.w, k.seed, k.gap || 0], i * 10)); gl.bindBuffer(gl.ARRAY_BUFFER, S.s); gl.bufferSubData(gl.ARRAY_BUFFER, 0, st); };
    E.innerPush = () => {
      if (!inn) return; const up = (b, d) => { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferSubData(gl.ARRAY_BUFFER, 0, d); };
      up(inn.S.d, E.inS); up(inn.W.d, E.inW); up(inn.pd, E.inP); up(inn.bd, E.inB); up(inn.bdD, E.inBv);
    };

    /* ---------- one picture ---------- */
    E.size = (w, h) => { if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; } };
    // the camera: { m: view × projection, R: rotation, eye, tx, ty (half widths of the view at distance 1), sx, sy (shift of the middle, in half screens) }
    E.camera = s => {
      const f = nrm(sub(s.look, s.eye)), r = nrm(crs(f, s.up || [0, 1, 0])), u = crs(r, f), asp = canvas.width / canvas.height, ty = Math.tan(s.fov * Math.PI / 360), tx = ty * asp, n = s.near || 0.02, fa = 600, sh = s.shift || [0, 0];
      const view = new Float32Array([r[0], u[0], -f[0], 0, r[1], u[1], -f[1], 0, r[2], u[2], -f[2], 0, -dt(r, s.eye), -dt(u, s.eye), dt(f, s.eye), 1]);
      const pr = new Float32Array([1 / tx, 0, 0, 0, 0, 1 / ty, 0, 0, -sh[0], -sh[1], -(fa + n) / (fa - n), -1, 0, 0, -2 * fa * n / (fa - n), 0]);
      return { m: mul(pr, view), r, u, f, eye: s.eye, tx, ty, sh };
    };
    const sub1 = (b, d) => { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferSubData(gl.ARRAY_BUFFER, 0, d); };
    // what changes is sent to the card once per picture, also when a headset draws it twice
    function send(s, eye, I, near) {
      // far things first: neurons are see-through, so they are sorted by distance
      const n = sets.nb, dst = sets.dst || (sets.dst = new Float32Array(n)); if (dst.length !== n) sets.dst = new Float32Array(n);
      for (let i = 0; i < n; i++) { const b = scene.balls[i]; sets.dst[i] = (b.x - eye[0]) ** 2 + (b.y - eye[1]) ** 2 + (b.z - eye[2]) ** 2; }
      sets.ord.sort((a, b) => sets.dst[b] - sets.dst[a]);
      const out = 1 - 0.8 * I;
      sets.ord.forEach((k, i) => { sets.bs2.set(sets.bsA.subarray(k * 7, k * 7 + 7), i * 7); const hide = k === s.focusBall ? 1 - near : 1; sets.bd2[i * 4] = E.balls[k * 4]; sets.bd2[i * 4 + 1] = E.balls[k * 4 + 1]; sets.bd2[i * 4 + 2] = E.balls[k * 4 + 2] * hide * out; sets.bd2[i * 4 + 3] = E.balls[k * 4 + 3]; });
      sub1(sets.bs, sets.bs2); sub1(sets.bd, sets.bd2); sub1(sets.td, E.tiles); if (sets.barDirty) { sub1(sets.ts, sets.tsA); sets.barDirty = false; }
      if (sets.nr && I < 0.98) sub1(sets.rd, E.rings);
    }
    E.draw = s => {
      if (gl.isContextLost() || !scene) return;
      const w = canvas.width, h = canvas.height; if (w !== W || h !== H) targets(w, h);
      const day = s.sky === 'day' ? 1 : 0; if (!sky[day]) sky[day] = bake(day);
      const C = s.cam || E.camera(s), I = inn ? s.inside || 0 : 0, near = inn ? s.close || 0 : 0;   // I: how much we are inside (0..1); near: how visible the inside is through the skin
      send(s, s.eye, I, near);
      gl.bindFramebuffer(gl.FRAMEBUFFER, T.fb); gl.viewport(0, 0, w, h); gl.disable(gl.BLEND); gl.disable(gl.DEPTH_TEST); gl.depthMask(true); gl.clearDepth(1); gl.clear(gl.DEPTH_BUFFER_BIT);
      paint(P, s, C, s.eye, w, h, 2 * C.ty / h * (s.dpr || 1), day, I, near, 0);
      finish(s, w, h, day);
    };
    E.drawViews = (s, fb, views) => {
      if (gl.isContextLost() || !scene || !views.length) return;
      E.prepare(); const day = s.sky === 'day' ? 1 : 0; if (!sky[day]) sky[day] = bake(day); lean();
      const I = inn ? s.inside || 0 : 0, near = inn ? s.close || 0 : 0, mid = [0, 1, 2].map(k => views.reduce((q, v) => q + v.eye[k], 0) / views.length); send(s, mid, I, near);
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.disable(gl.SCISSOR_TEST); gl.colorMask(true, true, true, true); gl.depthMask(true); gl.clearColor(0, 0, 0, 1); gl.clearDepth(1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.SCISSOR_TEST);   // the eyes stand side by side in one picture: nothing may spill from one into the other
      for (const v of views) {
        const p = v.p, C = { m: v.m, r: v.r, u: v.u, f: v.f, tx: 1 / p[0], ty: 1 / p[5], sh: [-p[8], -p[9]] }; gl.viewport(v.x, v.y, v.w, v.h); gl.scissor(v.x, v.y, v.w, v.h); gl.disable(gl.BLEND); gl.disable(gl.DEPTH_TEST);
        paint(X, s, C, v.eye, v.w, v.h, 2 * C.ty / v.h, day, I, near, day ? 0 : 1.5, sets.vr);
      }
      gl.disable(gl.SCISSOR_TEST);
    };
    // the scene for one eye, into the framebuffer that is bound. For a headset: P = its programs, tone > 0 at night, vr = its short lists (lean)
    function paint(P, s, C, eye, w, h, px, day, I, near, tone, vr) {
      const pal = s.pal, n = sets.nb, hues = { uPos: pal.pos, uNeg: pal.neg, uUp: pal.up, uDown: pal.down }, com = Object.assign({ uVP: C.m, uEye: eye, uDay: day, uTime: s.t, uPx: px, uX: C.r, uY: C.u, uBack: s.back ? 1 : 0, uSig: s.sig == null ? 1 : s.sig, uFog: s.fog || 110, uFoc: s.foc || 60, uAp: (s.ap || 0) * (day ? 0.8 : 1), uEnd: 0.95, uC1: pal.ink, uC2: pal.gold, uC3: pal.c3 || pal.ink, uC4: pal.c4 || pal.ink, uTone: tone }, hues);
      // sky
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, sky[day]); gl.bindVertexArray(B.none);
      P.sky.use().set({ uS: 0, uR: new Float32Array([...C.r, ...C.u, -C.f[0], -C.f[1], -C.f[2]]), uF: [C.tx, C.ty, -C.sh[0], -C.sh[1]], uGain: day ? 1 : 1 - 0.6 * I, uTone: tone }); gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL);
      gl.depthMask(false); P.dust.use().set(Object.assign({ uBox: 70, uRes: [w / 2, h / 2], uVel: s.vel || [0, 0, 0], uGain: 1 - I }, com)); gl.bindVertexArray(B.vDust); if (I < 0.98) gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, B.nd);
      gl.enable(gl.CULL_FACE); gl.cullFace(gl.BACK);
      gl.depthMask(true); P.core.use().set(Object.assign({ uScale: 0.40, uWob: 0, uNr: s.clear ? 1 : 0 }, com)); gl.bindVertexArray(vr ? vr.core : sets.vC); gl.drawElementsInstanced(gl.TRIANGLES, vr ? B.n2 : B.n3, gl.UNSIGNED_SHORT, 0, n);
      P.tile.use().set(com); gl.bindVertexArray(sets.vT); gl.drawElementsInstanced(gl.TRIANGLES, 36, gl.UNSIGNED_SHORT, 0, sets.nt);
      gl.disable(gl.CULL_FACE); gl.depthMask(false);
      if (sets.nr && I < 0.98) { P.ring.use().set(com); gl.bindVertexArray(sets.vR); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, sets.nr); }
      const Lp = (s.linksUp && P.linkY) || P.link, Dp = (s.linksUp && P.dotY) || P.dot, lk = (S, o, dots) => {
        Lp.use().set(Object.assign({ uWide: 1, uFade: 0.9, uGain: 1, uDash: 0.9, uSpeed: 5, uLam: 6.25, uWave: s.wave || NOWAVE }, com, o)); gl.bindVertexArray(S.vL); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 2 * (SEG + 1), S.n);
        if (!dots) return; Dp.use().set(Object.assign({ uSpeed: 5, uSize: 1.35, uFade: 0.9, uGain: 1 }, com, o)); gl.bindVertexArray(S.vD);
        for (let k = 0; k < dots; k++) { Dp.set({ uK: k / dots }); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, S.n); }
      };
      if (!vr || vr.lk.n) lk(vr ? vr.lk : sets.links, { uWide: s.wide || 1, uFade: s.fade || 0.9, uGain: (s.gain || 1) * (1 - 0.85 * I) }, s.dots == null ? 3 : s.dots);
      if (vr && !day && I < 0.9) { P.halo.use().set(com); gl.bindVertexArray(vr.halo); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, n); }
      gl.enable(gl.CULL_FACE); P.skin.use().set(Object.assign({ uScale: 1, uWob: 0.05, uNr: s.clear ? 1 : 0 }, com));
      if (vr) { gl.bindVertexArray(vr.far); gl.drawElementsInstanced(gl.TRIANGLES, B.n2, gl.UNSIGNED_SHORT, 0, n - vr.near); gl.bindVertexArray(vr.close); gl.drawElementsInstanced(gl.TRIANGLES, B.n3, gl.UNSIGNED_SHORT, 0, vr.near); }
      else { gl.bindVertexArray(sets.vS); gl.drawElementsInstanced(gl.TRIANGLES, B.n3, gl.UNSIGNED_SHORT, 0, n); }
      // the inside
      if (inn && near > 0.01) {
        const N = innDef, one = new Float32Array([N.val || 0, 0, 1, N.off || 0]); sub1(inn.oneD, one);
        gl.cullFace(gl.FRONT); P.wall.use().set(Object.assign({ uScale: 1, uWob: 0, uIn: near * (0.35 + 0.65 * I) }, com)); gl.bindVertexArray(inn.vW); gl.drawElementsInstanced(gl.TRIANGLES, B.n5, gl.UNSIGNED_SHORT, 0, 1); gl.disable(gl.CULL_FACE);
        P.port.use().set(Object.assign({ uC: N.c, uIn: near }, com)); gl.bindVertexArray(inn.vP); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, inn.np);
        if (N.gate) { P.gate.use().set(Object.assign({}, com, { uC: N.gate.c, uR: N.gate.r, uOpen: N.gate.open, uIn: near, uCol: N.gate.col })); gl.bindVertexArray(B.vGate); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); }
        gl.depthMask(true); gl.enable(gl.CULL_FACE); gl.cullFace(gl.BACK); P.core.use().set(Object.assign({ uScale: 1, uWob: 0, uNr: 0 }, com)); gl.bindVertexArray(inn.vB); gl.drawElementsInstanced(gl.TRIANGLES, B.n3, gl.UNSIGNED_SHORT, 0, inn.nb); gl.disable(gl.CULL_FACE); gl.depthMask(false);
        const r = N.r; lk(inn.W, { uFade: 0.04 * r, uGain: near * 0.9, uDash: 0, uSig: 0, uBack: 0, uC3: day ? N.col : N.col.map(v => v * 0.75 + 0.45) }, 0);
        P.mote.use().set(Object.assign({}, com, { uC: N.c, uTo: N.to || [0, 0, 0], uR: r, uH: h, uIn: near, uCol: N.col })); gl.bindVertexArray(B.vMote); gl.drawArrays(gl.POINTS, 0, 1100);
        lk(inn.S, { uFade: 0.34 * r, uGain: near * 0.5, uDash: 14 / r, uSpeed: 0.5 * r, uLam: 0.5 * r, uWave: NOWAVE }, 0);
        P.dot.use().set(Object.assign({}, com, { uSpeed: 0.5 * r, uSize: 1.5, uFade: 0.10 * r, uGain: near * 0.7, uEnd: 0.72 })); gl.bindVertexArray(inn.S.vD);
        for (let k = 0; k < 3; k++) { P.dot.set({ uK: k / 3 }); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, inn.S.n); }
        if (I < 0.99) { gl.enable(gl.CULL_FACE); sub1(inn.oneD, new Float32Array([(N.val || 0) * 0.5, s.focusGlow || 0, 0.55 * near * (1 - I), N.off || 0])); P.skin.use().set(Object.assign({ uScale: 1, uWob: 0.05, uNr: 0 }, com)); gl.bindVertexArray(inn.vSk); gl.drawElementsInstanced(gl.TRIANGLES, B.n5, gl.UNSIGNED_SHORT, 0, 1); }
      }
      if (s.tube && s.tube.on > 0.01 && P.tube) { const t = s.tube; gl.disable(gl.CULL_FACE); P.tube.use().set(Object.assign({}, com, { uA: t.a, uB: t.b, uBow: t.bow, uRad: t.r, uW: t.v, uIn: t.on })); gl.bindVertexArray(B.vTube); gl.drawElements(gl.TRIANGLES, B.nTube, gl.UNSIGNED_SHORT, 0); }
      gl.disable(gl.CULL_FACE); gl.disable(gl.DEPTH_TEST); gl.disable(gl.BLEND); gl.depthMask(true); gl.bindVertexArray(null);
    }
    // the last passes of the flat picture: light that spills over, the tone curve, the edges of the lens
    function finish(s, w, h, day) {
      if (MS) { gl.bindFramebuffer(gl.READ_FRAMEBUFFER, T.fb); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, T.res); gl.blitFramebuffer(0, 0, w, h, 0, 0, w, h, gl.COLOR_BUFFER_BIT, gl.NEAREST); gl.invalidateFramebuffer(gl.READ_FRAMEBUFFER, [gl.COLOR_ATTACHMENT0, gl.DEPTH_ATTACHMENT]); }
      // light that spills over: smaller and smaller copies of the bright parts, added back up
      gl.bindVertexArray(B.none); const lv = T.lv;
      if (!day) {
        let src = T.tex, sw = w, sh = h;
        lv.forEach((l, i) => { gl.bindFramebuffer(gl.FRAMEBUFFER, l.f); gl.viewport(0, 0, l.w, l.h); gl.bindTexture(gl.TEXTURE_2D, src); P.down.use().set({ uS: 0, uD: [1 / sw, 1 / sh], uCut: i ? 0 : 0.55 }); gl.drawArrays(gl.TRIANGLES, 0, 3); src = l.t; sw = l.w; sh = l.h; });
        gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
        for (let i = lv.length - 1; i > 0; i--) { const a = lv[i], b = lv[i - 1]; gl.bindFramebuffer(gl.FRAMEBUFFER, b.f); gl.viewport(0, 0, b.w, b.h); gl.bindTexture(gl.TEXTURE_2D, a.t); P.up.use().set({ uS: 0, uD: [0.5 / a.w, 0.5 / a.h], uAmt: 0.85 }); gl.drawArrays(gl.TRIANGLES, 0, 3); }
        gl.disable(gl.BLEND);
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, w, h);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, lv[0].t); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, T.tex);
      gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, lv[lv.length - 1].t); gl.activeTexture(gl.TEXTURE0);
      P.out.use().set({ uS: 0, uB: 1, uL: 2, uDay: day, uBloom: s.bloom == null ? 0.42 : s.bloom, uTime: s.t % 10, uCut: s.cut || 0, uAber: (s.aber || 0) * (day ? 0.25 : 1), uAsp: [Math.min(1.4, w / h), 1] }); gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.bindVertexArray(null);
    };
    const onLost = e => { e.preventDefault(); E.lost = true; }, onBack = () => { E.lost = false; sets = {}; inn = null; init(); if (scene) E.build(scene); if (opt.onRestore) opt.onRestore(); };
    canvas.addEventListener('webglcontextlost', onLost); canvas.addEventListener('webglcontextrestored', onBack);
    E.destroy = () => { canvas.removeEventListener('webglcontextlost', onLost); canvas.removeEventListener('webglcontextrestored', onBack); const x = gl.getExtension('WEBGL_lose_context'); if (x) x.loseContext(); };
    init();
    return E;
  }
  window.WorldGL = { create, nrm, crs, sub, dt };
})();
