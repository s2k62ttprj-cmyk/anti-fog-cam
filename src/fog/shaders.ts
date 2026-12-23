import { BINS, TILES_X, TILES_Y } from "./analysis";
import { T_MIN } from "./params";

const HEAD = `#version 300 es
precision highp float;
in vec2 uv; out vec4 o;
const vec3 LUMA = vec3(.299,.587,.114);
`;

export const VERT = `#version 300 es
out vec2 uv;
void main(){ vec2 p = vec2((gl_VertexID<<1)&2, gl_VertexID&2); uv = p; gl_Position = vec4(p*2.-1.,0.,1.); }`;

/** Area-average downsample: 4x4 bilinear taps cover up to an 8x reduction. */
export const DOWN = HEAD + `
uniform sampler2D src; uniform vec2 dst; uniform vec2 scale;
void main(){
  vec3 s = vec3(0.); vec2 q = uv*scale;
  if (q.x > 1. || q.y > 1.) { o = vec4(vec3(114./255.),1.); return; }
  for(int y=0;y<4;y++) for(int x=0;x<4;x++) s += texture(src, q + (vec2(x,y)-1.5)*.25*scale/dst).rgb;
  o = vec4(s/16.,1.);
}`;

/** Dark channel prior, pass 1: per-pixel minimum of I/A, then a horizontal minimum filter. */
export const DARK_H = HEAD + `
uniform sampler2D src; uniform vec3 A; uniform vec2 px;
void main(){ float m = 1.; for(int i=-3;i<=3;i++){ vec3 c = texture(src, uv+vec2(float(i)*px.x,0.)).rgb/A; m = min(m, min(c.r,min(c.g,c.b))); } o = vec4(m,0.,0.,1.); }`;

/** Pass 2: vertical minimum, then packs the guided-filter moments, centred on 0.5 to save half-float precision. */
export const MOMENTS = HEAD + `
uniform sampler2D dark; uniform sampler2D src; uniform vec2 px;
void main(){
  float m = 1.; for(int i=-3;i<=3;i++) m = min(m, texture(dark, uv+vec2(0.,float(i)*px.y)).r);
  float p = .5 - m, I = dot(texture(src,uv).rgb,LUMA)-.5;
  o = vec4(I, p, I*p, I*I);
}`;

export const BLUR = HEAD + `
uniform sampler2D src; uniform vec2 dir;
void main(){ vec4 s = vec4(0.); for(int i=-7;i<=7;i++) s += texture(src, uv+dir*float(i)); o = s/15.; }`;

/** Guided filter coefficients: full-haze transmission t = a*I + b follows edges in the image instead of the patch grid. */
export const COEFF = HEAD + `
uniform sampler2D src;
void main(){ vec4 m = texture(src,uv); float a = (m.b-m.r*m.g)/(max(m.a-m.r*m.r,0.)+1.5e-3); o = vec4(a, m.g-a*m.r, 0., 1.); }`;

/** Recovery on the thumbnail; alpha carries transmission for the statistics and the visibility ladder. */
export const RECOVER_SMALL = HEAD + `
uniform sampler2D src; uniform sampler2D coef; uniform vec3 A; uniform float omega;
void main(){
  vec3 c = texture(src,uv).rgb; vec2 k = texture(coef,uv).rg;
  float t = clamp(k.x*(dot(c,LUMA)-.5)+k.y+.5, 0., 1.);
  o = vec4((c-A)/max(1.-omega*(1.-t),${T_MIN})+A, t);
}`;

/** The full-resolution pass: denoise, halo-limited sharpen, haze removal, CLAHE, gamma, saturation. */
export const ENHANCE = HEAD + `
uniform sampler2D src; uniform sampler2D coef; uniform sampler2D lut;
uniform vec2 px; uniform vec3 A;
uniform float omega, clahe, gamma, sat, sharpen, denoise;
float curve(vec2 tile, float l){
  vec2 t = clamp(tile, vec2(0.), vec2(${TILES_X - 1}., ${TILES_Y - 1}.));
  float b = clamp(l*${BINS}.-.5, 0., ${BINS - 1}.);
  return texture(lut, vec2((t.x*${BINS}.+b+.5)/${TILES_X * BINS}., (t.y+.5)/${TILES_Y}.)).r;
}
void main(){
  vec3 c0 = texture(src,uv).rgb;
  float l0 = dot(c0,LUMA);
  vec2 k = texture(coef,uv).rg;
  float t = max(1.-omega*(1.-clamp(k.x*(l0-.5)+k.y+.5, 0., 1.)), ${T_MIN});
  // 3x3 neighbourhood: bilateral mean for noise, plain mean for detail, min/max to bound overshoot.
  // The range sigma is in source units; low t amplifies noise by 1/t, so denoise more there.
  float nk = 1./(2.*pow(.012+.05*denoise*(1.-t*.7),2.));
  vec3 bs = c0; float bw = 1., ls = l0, lo = l0, hi = l0;
  for(int y=-1;y<=1;y++) for(int x=-1;x<=1;x++){
    if(x==0&&y==0) continue;
    vec3 c = texture(src, uv+vec2(x,y)*px).rgb; float l = dot(c,LUMA), d = l-l0;
    float w = exp(-d*d*nk); bs += c*w; bw += w; ls += l; lo = min(lo,l); hi = max(hi,l);
  }
  vec3 c = mix(c0, bs/bw, step(.001,denoise)*(1.-.5*t));
  float detail = l0-ls/9.;
  // Ignore detail at noise level, never push past the local range by more than a sliver.
  detail *= smoothstep(.004,.02,abs(detail));
  float ln = clamp(l0+sharpen*1.6*detail, lo-.008, hi+.008);
  c += ln-l0;
  vec3 J = max((c-A)/t+A, 0.);
  float l = dot(J,LUMA);
  // Colour is mostly gone where little light gets through; amplifying what is left paints false tints.
  J = max(mix(vec3(l), J, mix(.35, 1., smoothstep(${T_MIN}, .75, t))), 0.);
  if(clahe > 0.){
    vec2 g = uv*vec2(${TILES_X}.,${TILES_Y}.)-.5, f = fract(g), i = floor(g); float q = min(l,1.);
    float e = mix(mix(curve(i,q),curve(i+vec2(1,0),q),f.x), mix(curve(i+vec2(0,1),q),curve(i+vec2(1,1),q),f.x), f.y);
    J *= mix(1., clamp(e/max(l,.02), .6, 2.2), clahe);
  }
  J = pow(J, vec3(gamma));
  l = dot(J,LUMA);
  o = vec4(mix(vec3(l), J, sat), 1.);
}`;

/** Puts the result on screen, with the original to the left of \`split\`. */
export const PRESENT = HEAD + `
uniform sampler2D a; uniform sampler2D b; uniform float split;
void main(){ vec2 q = vec2(uv.x,1.-uv.y); o = vec4((uv.x < split ? texture(a,q) : texture(b,q)).rgb, 1.); }`;
