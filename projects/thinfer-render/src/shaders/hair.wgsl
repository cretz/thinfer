// Fiber hair (after common.wgsl + scene.wgsl): child fibers grown around
// guide polylines, expanded to camera- (or light-) facing ribbons at least a
// pixel (texel) wide; `tan.w` carries the fiber's coverage of that width,
// resolved by stochastic transparency + accumulation.

struct GuidePoint {
  pos: vec4f,   // xyz, ribbon (clump) width
  side: vec4f,  // across direction, texture column u
  color: vec4f, // linear fiber color, ambient visibility
  bent: vec4f,  // bent normal, guide length (m)
}

struct Hair {
  points: u32,     // per guide
  children: u32,   // fibers per guide
  fiber: f32,      // fiber width (m)
  spread: f32,     // clump radius / ribbon half width
  curl: vec4f,     // coil period along the hair, coil radius (m); 0 straight; palette size
  tint: vec4f,     // fiber color scale (rgb)
  palette: array<vec4f, 8>, // strand colors over their mean (a fiber takes one)
}

@group(3) @binding(0) var<storage, read> guide_pts: array<GuidePoint>;
@group(3) @binding(1) var<uniform> hair: Hair;

fn hash_u(a: u32, b: u32, c: u32) -> f32 { return hash3(vec3u(a, b, c)); }

// A lock's spread at its tip, against its root (groom tools' clump
// default), and how much shorter than its guide a child fiber may end.
const CLUMP_TIP: f32 = 0.3;
const CHILD_SHORTER: f32 = 0.35;
// Share of a fiber's length over which its coverage grows in from the root
// (a fixed few millimeters brought the hairline's hard edge back; a
// centimeter widened the parting).
const ROOT_FADE: f32 = 0.08;

fn strand_vertex(vi: u32, ii: u32, shadow: bool) -> VOut {
  let guide = ii / hair.children;
  let child = ii % hair.children;
  let seg = vi / 6u;
  let corner = vi % 6u;
  // Two triangles per segment: (0,-) (0,+) (1,-) / (1,-) (0,+) (1,+).
  var along = array<u32, 6>(0u, 0u, 1u, 1u, 0u, 1u);
  var across = array<f32, 6>(-1.0, 1.0, -1.0, -1.0, 1.0, 1.0);
  let k = seg + along[corner];
  let base = guide * hair.points;
  let gp = guide_pts[base + k];
  let prev = guide_pts[base + max(k, 1u) - 1u].pos.xyz;
  let next = guide_pts[base + min(k + 1u, hair.points - 1u)].pos.xyz;
  let t_along = f32(k) / f32(hair.points - 1u);
  let tdir = normalize(next - prev + vec3f(1e-7));
  let side = normalize(gp.side.xyz - tdir * dot(gp.side.xyz, tdir) + vec3f(1e-7));
  let bin = cross(tdir, side);
  var p = gp.pos.xyz;
  // Each fiber its own length (a lock's hairs end at different places, so
  // its end comes to a point instead of a cut edge).
  var len_c = 1.0;
  if (child > 0u) {
    len_c = 1.0 - CHILD_SHORTER * hash_u(guide, child, 61u);
    // Child fiber: a fixed spot in the clump's cross-section, drawn in
    // toward the guide along the length (hair gathers into locks toward its
    // tips; spread evenly, neighbouring guides merged into one sheet), with
    // a little independent waviness.
    let ang = hash_u(guide, child, 11u) * 2.0 * PI;
    let gather = mix(1.0, CLUMP_TIP, smoothstep(0.3, 1.0, t_along));
    let rad = sqrt(hash_u(guide, child, 23u)) * 0.5 * gp.pos.w * hair.spread * gather;
    let wav = 0.15 * gp.pos.w * t_along * sin(t_along * 9.0 + hash_u(guide, child, 37u) * 6.28);
    p += side * (cos(ang) * rad + wav) + bin * (sin(ang) * rad);
  }
  // Curly hair: every fiber coils around its place in the lock, each in its
  // own phase (a lock's hairs do not turn in step), the coil growing in
  // over its first quarter turn (the follicle's own curve sets the coil
  // from the scalp; grown in over a whole period, short coily hair, under
  // two periods long, hung as a straight fringe at the hairline). Its own
  // direction (the coil's) faces its ribbon and shades it.
  var fdir = tdir;
  // Radius 0: the guides draw the curl themselves; fibers follow their lock.
  if (hair.curl.x > 0.0 && hair.curl.y > 0.0) {
    let s = t_along * gp.bent.w;
    let ph = 2.0 * PI * (s / hair.curl.x + hash_u(guide, child, 71u));
    let grow = smoothstep(0.0, 0.25 * hair.curl.x, s);
    let r = hair.curl.y * grow;
    p += (side * cos(ph) + bin * sin(ph)) * r;
    fdir = normalize(tdir + (bin * cos(ph) - side * sin(ph)) * (r * 2.0 * PI / hair.curl.x));
  }
  // Facing direction and the size of one pixel (texel) at the fiber.
  var view_dir: vec3f;
  var px: f32;
  if (shadow) {
    view_dir = frame.boxes[0].dir.xyz;
    px = frame.shadow2.x;
  } else {
    view_dir = normalize(frame.cam_pos.xyz - p);
    px = 2.0 * distance(frame.cam_pos.xyz, p) / (frame.proj[1][1] * frame.viewport.y);
  }
  let taper = (1.0 - 0.85 * smoothstep(0.75 * len_c, len_c, t_along)) * step(t_along, len_c);
  let fiber = hair.fiber * taper;
  // Past its end a fiber has no width at all (not the pixel minimum).
  let w = max(fiber, px) * step(t_along, len_c);
  let wdir = normalize(cross(fdir, view_dir) + vec3f(1e-7));
  p += wdir * across[corner] * 0.5 * w;
  var o: VOut;
  if (shadow) {
    o.clip = frame.shadow_vp * vec4f(p, 1.0);
  } else {
    o.clip = frame.view_proj * vec4f(p, 1.0);
  }
  o.world = p;
  // Fiber color (with a per-fiber brightness variation) rides in nrm.
  let c0 = guide_pts[base + seg].color.rgb;
  let c1 = guide_pts[base + min(seg + 1u, hair.points - 1u)].color.rgb;
  // Locks differ a little in brightness (+-15%): at +-30% each guide read
  // as a painted bar down the hanging hair.
  let clump = 0.85 + 0.3 * hash_u(guide, 0u, 53u);
  // Each lock one of the photo's strand colors (over their mean: the guide
  // keeps its own shade), its fibers a little brightness spread. Per fiber
  // the colors drew hay: fine-scale contrast 1.9x the photo's (sP), the
  // lock scale 0.6-0.8x (hairspec).
  let np = u32(hair.curl.z);
  var own = vec3f(0.8 + 0.4 * hash_u(guide, child, 51u));
  if (np > 0u) {
    own *= hair.palette[min(u32(hash_u(guide, 0u, 57u) * f32(np)), np - 1u)].rgb;
  }
  o.nrm = mix(c0, c1, f32(along[corner])) * clump * own * hair.tint.rgb;
  // uv.x: a per-fiber id (stochastic coverage seed), uv.y: hair ambient visibility.
  let b0 = guide_pts[base + seg].bent.xyz;
  let b1 = guide_pts[base + min(seg + 1u, hair.points - 1u)].bent.xyz;
  // extra.w: the fiber's own color over the drawn one (the scatter gain
  // and a solve's tint taken back out: light crossing a fiber once is
  // tinted by what it absorbs).
  let lift = max(hair.curl.w * dot(hair.tint.rgb, vec3f(1.0 / 3.0)), 1e-3);
  o.extra = vec4f(normalize(mix(b0, b1, f32(along[corner])) + vec3f(1e-6)), 1.0 / lift);
  let ao0 = guide_pts[base + seg].color.a;
  let ao1 = guide_pts[base + min(seg + 1u, hair.points - 1u)].color.a;
  o.uv = vec2f(bitcast<f32>((guide * 131u + child) | 0x3f800000u), mix(ao0, ao1, f32(along[corner])));
  // Roots leave the scalp as single hairs, not a cut edge: coverage grows in
  // over the first stretch of the fiber.
  let root = smoothstep(0.0, ROOT_FADE, t_along);
  o.tan = vec4f(fdir, root * fiber / max(w, 1e-12));
  return o;
}

@vertex
fn vs_strand(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  return strand_vertex(vi, ii, false);
}

@vertex
fn vs_strand_shadow(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  return strand_vertex(vi, ii, true);
}
