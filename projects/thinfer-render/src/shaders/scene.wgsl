// Scene geometry passes (after common.wgsl): shadow, prepass, main.

@group(2) @binding(0) var t_shadow: texture_depth_2d;
@group(2) @binding(1) var t_hair_shadow: texture_depth_2d;
@group(2) @binding(2) var s_cmp: sampler_comparison;
@group(2) @binding(3) var t_env: texture_cube<f32>;
@group(2) @binding(4) var s_lin: sampler;
@group(2) @binding(5) var t_ao: texture_2d<f32>;
@group(2) @binding(6) var t_hair_back: texture_depth_2d;

@vertex
fn vs_main(v: VIn) -> VOut {
  var o: VOut;
  o.extra = vec4f(0.0);
  o.clip = frame.view_proj * vec4f(v.pos, 1.0);
  o.world = v.pos;
  o.nrm = v.nrm;
  o.uv = v.uv;
  o.tan = v.tan;
  return o;
}

@vertex
fn vs_shadow(v: VIn) -> VOut {
  var o: VOut;
  o.extra = vec4f(0.0);
  o.clip = frame.shadow_vp * vec4f(v.pos, 1.0);
  o.world = v.pos;
  o.nrm = v.nrm;
  o.uv = v.uv;
  o.tan = v.tan;
  return o;
}

// Per-layer seed: fibers carry a fiber id in uv.y's fraction bits, other
// surfaces hash their position.
fn fiber_seed(i: VOut) -> u32 {
  if (role() == ROLE_STRAND) { return bitcast<u32>(i.uv.x); }
  return layer_seed(i.world);
}

// Alpha of a fragment: fibers carry their coverage in tan.w.
fn frag_alpha(i: VOut) -> f32 {
  let a = base_alpha(i.uv);
  if (role() == ROLE_STRAND) { return i.tan.w; }
  return a;
}

// Sheer cloth (blended PBR, cutoff 0): seen at a slant its yarns cover
// more. Light crossing a thin layer at angle theta to its normal crosses
// 1 / cos(theta) of its depth: it passes (1 - a)^(1 / cos theta).
fn sheer_alpha(a: f32, i: VOut) -> f32 {
  if (role() != ROLE_PBR || mat.p0.w != 0.0 || a >= 1.0) { return a; }
  let v = normalize(frame.cam_pos.xyz - i.world);
  let c = max(abs(dot(normalize(i.nrm), v)), 1e-3);
  return 1.0 - pow(1.0 - a, 1.0 / c);
}

@fragment
fn fs_shadow(i: VOut) {
  if (!alpha_keep(frag_alpha(i), i.clip.xy, fiber_seed(i))) { discard; }
}

// View-space normal for ambient occlusion.
@fragment
fn fs_prepass(i: VOut, @builtin(front_facing) ff: bool) -> @location(0) vec4f {
  if (!alpha_keep(sheer_alpha(frag_alpha(i), i), i.clip.xy, fiber_seed(i))) { discard; }
  var n = normalize(i.nrm);
  if (!ff) { n = -n; }
  let r = role();
  if (role() == ROLE_STRAND) {
    // Fibers: the normal facing the camera across the strand.
    let t = normalize(i.tan.xyz);
    let v = normalize(frame.cam_pos.xyz - i.world);
    n = normalize(v - t * dot(v, t));
  }
  let vn = (frame.view * vec4f(n, 0.0)).xyz;
  // Alpha: the role + 1 (0 = nothing drawn), for the screen passes.
  return vec4f(vn, f32(r) + 1.0);
}

// --- Shadows ---

struct ShadowSample {
  vis: f32,        // opaque visibility (soft)
  hair: f32,       // transmittance through hair
  thickness: f32,  // meters of occluder in front of the point (transmission)
}

fn poisson(i: u32) -> vec2f {
  var p = array<vec2f, 16>(
    vec2f(-0.94201624, -0.39906216), vec2f(0.94558609, -0.76890725), vec2f(-0.094184101, -0.92938870),
    vec2f(0.34495938, 0.29387760), vec2f(-0.91588581, 0.45771432), vec2f(-0.81544232, -0.87912464),
    vec2f(-0.38277543, 0.27676845), vec2f(0.97484398, 0.75648379), vec2f(0.44323325, -0.97511554),
    vec2f(0.53742981, -0.47373420), vec2f(-0.26496911, -0.41893023), vec2f(0.79197514, 0.19090188),
    vec2f(-0.24188840, 0.99706507), vec2f(-0.81409955, 0.91437590), vec2f(0.19984126, 0.78641367),
    vec2f(0.14383161, -0.14100790));
  return p[i];
}

// `fwd`: the fraction of light a hair fiber passes on forward (light hair
// is translucent): the hair shadow's extinction scales with 1 - fwd.
fn shadow_at(world: vec3f, n: vec3f, frag: vec2f, fwd: f32) -> ShadowSample {
  var s: ShadowSample;
  s.vis = 1.0;
  s.hair = 1.0;
  s.thickness = 1.0;
  let l = frame.boxes[0].dir.xyz;
  let nol = dot(n, l);
  // Normal offset scaled by the texel footprint.
  let texel_m = frame.shadow2.x;
  let p = world + n * texel_m * 1.5 * (1.0 - abs(nol)) + l * texel_m * 0.5;
  let c = frame.shadow_vp * vec4f(p, 1.0);
  let uv = c.xy * vec2f(0.5, -0.5) + 0.5;
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { return s; }
  let z = c.z;
  let dims = vec2f(textureDimensions(t_shadow));
  let rot = hash3(vec3u(vec2u(frag), u32(frame.jitter.z) + 7u)) * 2.0 * PI;
  let cr = cos(rot);
  let sr = sin(rot);
  // Blocker search (PCSS).
  let search = frame.shadow.w;
  var blockers = 0.0;
  var bsum = 0.0;
  var zmin = z;
  for (var k = 0u; k < 16u; k++) {
    let o = poisson(k);
    let ro = vec2f(o.x * cr - o.y * sr, o.x * sr + o.y * cr) * search;
    let d = textureLoad(t_shadow, vec2i((uv + ro) * dims), 0);
    if (d < z) { blockers += 1.0; bsum += d; zmin = min(zmin, d); }
  }
  if (blockers > 0.0) {
    let avg = bsum / blockers;
    // Penumbra grows with receiver-blocker distance (light angular size).
    // Penumbra (uv) = blocker distance (m) x light angular size, in shadow-map uv.
    let pen = clamp((z - avg) * frame.shadow.y * tan(frame.boxes[0].dir.w) * frame.shadow.x / texel_m, frame.shadow.x * 1.5, search);
    var v = 0.0;
    for (var k = 0u; k < 16u; k++) {
      let o = poisson(k);
      let ro = vec2f(o.x * cr - o.y * sr, o.x * sr + o.y * cr) * pen;
      v += textureSampleCompareLevel(t_shadow, s_cmp, uv + ro, z);
    }
    s.vis = v / 16.0;
  }
  // Thickness for transmission: from the nearest occluder toward the light.
  let dfront = textureLoad(t_shadow, vec2i(uv * dims), 0);
  s.thickness = max(z - dfront, 0.0) * frame.shadow.y;
  // Hair: deep-shadow approximation (density x depth inside the hair
  // volume), from the volume's front toward the light: the nearest fiber
  // within a mean free path (1 / density). From the first fiber in each
  // texel (fibers are sparse in the map), the depth jumped fiber to fiber:
  // neighboring hairs took very different light, dark streaks between them
  // (the "fiber optic" look; hairspec's fine band 1.6x the photo's).
  let mfp_uv = frame.shadow.x / (max(frame.shadow.z, 1.0) * texel_m);
  // The light passes through hair only as far as the volume's back: past
  // it (skin behind hanging hair) the gap is air. The volume at a point of
  // the map: the nearest fiber's depth and the farthest back within a mean
  // free path.
  var front = 1.0;
  var back = 0.0;
  for (var k = 0u; k < 16u; k++) {
    let o = poisson(k);
    let ro = vec2f(o.x * cr - o.y * sr, o.x * sr + o.y * cr) * mfp_uv;
    let q = vec2i((uv + ro) * dims);
    front = min(front, textureLoad(t_hair_shadow, q, 0));
    back = max(back, textureLoad(t_hair_back, q, 0));
  }
  // A penumbra as the opaque shadow's: the key is an area light, so past
  // the hair's edge its shadow fades over the receiver-to-hair distance
  // times the light's angular size (without it, hair beside a cheek laid a
  // hard-edged patch on it). The transmittance averaged over that disc,
  // each tap reading the volume around it.
  let gap = max(z - front, 0.0) * frame.shadow.y;
  let pen = gap * tan(frame.boxes[0].dir.w) * frame.shadow.x / texel_m;
  let ext = frame.shadow.z * (1.0 - fwd) * frame.shadow.y;
  if (pen <= mfp_uv || front >= 1.0) {
    s.hair = exp(-ext * max(min(z, back) - front, 0.0));
    return s;
  }
  var t = 0.0;
  for (var k = 0u; k < 16u; k++) {
    let o = poisson(k);
    let at = uv + vec2f(o.x * cr - o.y * sr, o.x * sr + o.y * cr) * pen;
    var f = 1.0;
    var b = 0.0;
    for (var j = 0u; j < 4u; j++) {
      let oj = poisson((k * 4u + j) % 16u);
      let q = vec2i((at + vec2f(oj.y * cr + oj.x * sr, oj.x * cr - oj.y * sr) * mfp_uv) * dims);
      f = min(f, textureLoad(t_hair_shadow, q, 0));
      b = max(b, textureLoad(t_hair_back, q, 0));
    }
    t += exp(-ext * max(min(z, b) - f, 0.0));
  }
  s.hair = t / 16.0;
  return s;
}

// A box's visibility: the key by its shadows; the fills, broad and standing
// in for the room's bounce, by the ambient occlusion `occl` (a socket, a
// nostril, a mouth's corner hides most of a broad light; lit unoccluded,
// the fills flattened the face and lit the eye whites 1.22x the photo's).
fn box_visible(k: u32, sh: ShadowSample, occl: f32) -> f32 {
  if (frame.boxes[k].irradiance.w > 0.5) { return sh.vis * sh.hair; }
  return occl;
}

// Soft area light falloff: wrap NoL by the box's angular size.
fn area_nol(nol: f32, radius: f32) -> f32 {
  let w = sin(radius);
  return clamp((nol + w) / (1.0 + w), 0.0, 1.0) * clamp((nol + w) / (1.0 + w), 0.0, 1.0) * (1.0 + w) / (1.0 + w * w * 0.5) ;
}

// Prefiltered environment at a roughness.
fn env_spec(r: vec3f, rough: f32) -> vec3f {
  let lod = rough * (frame.env.y - 1.0);
  return textureSampleLevel(t_env, s_lin, r, lod).rgb * frame.env.x;
}

// Multi-bounce ambient occlusion (Jimenez 2016): light bounced off nearby
// surfaces of the same albedo fills creases, per channel (warm in skin).
fn ao_multi(ao: f32, albedo: vec3f) -> vec3f {
  let a = 2.0404 * albedo - 0.3324;
  let b = -4.7951 * albedo + 0.6417;
  let c = 2.7552 * albedo + 0.6903;
  return max(vec3f(ao), ((ao * a + b) * ao + c) * ao);
}

fn screen_ao(frag: vec2f) -> f32 {
  return textureLoad(t_ao, vec2i(frag), 0).r;
}

// The key's screen-space contact shadow (1 = lit).
fn screen_contact(frag: vec2f) -> f32 {
  return textureLoad(t_ao, vec2i(frag), 0).g;
}

// Specular occlusion from ambient occlusion (Lagarde).
fn spec_occ(nov: f32, ao: f32, rough: f32) -> f32 {
  return clamp(pow(nov + ao, exp2(-16.0 * rough - 1.0)) - 1.0 + ao, 0.0, 1.0);
}

// Skin transmittance through `d` meters (sum of Gaussians, d'Eon's skin fit).
fn skin_transmittance(d_m: f32) -> vec3f {
  let d = d_m * 1000.0; // mm
  let dd = -d * d;
  return vec3f(0.233, 0.455, 0.649) * exp(dd / 0.0064) +
         vec3f(0.100, 0.336, 0.344) * exp(dd / 0.0484) +
         vec3f(0.118, 0.198, 0.0) * exp(dd / 0.187) +
         vec3f(0.113, 0.007, 0.007) * exp(dd / 0.567) +
         vec3f(0.358, 0.004, 0.0) * exp(dd / 1.99) +
         vec3f(0.078, 0.0, 0.0) * exp(dd / 7.41);
}

// --- Skin micro relief (pores, fine texture), object space ---

fn hash33(p: vec3f) -> vec3f {
  var q = vec3u(bitcast<vec3u>(p * 1.0));
  q = q * vec3u(1664525u, 1013904223u, 2654435769u);
  q.x += q.y * q.z; q.y += q.z * q.x; q.z += q.x * q.y;
  q ^= q >> vec3u(16u);
  q.x += q.y * q.z; q.y += q.z * q.x; q.z += q.x * q.y;
  return vec3f(q & vec3u(0xffffffu)) / 16777216.0;
}

// Worley (cellular) distance to the nearest feature point, cells of 1.
fn worley(p: vec3f) -> f32 {
  let c = floor(p);
  var d = 8.0;
  for (var z = -1; z <= 1; z++) {
    for (var y = -1; y <= 1; y++) {
      for (var x = -1; x <= 1; x++) {
        let cell = c + vec3f(f32(x), f32(y), f32(z));
        let f = cell + hash33(cell);
        d = min(d, distance(p, f));
      }
    }
  }
  return d;
}

// Skin height (m) at a point: pores as soft pits on a ~0.45 mm grid, plus
// finer cross-hatched relief.
fn skin_height(p: vec3f) -> f32 {
  let s = p / 0.00045;
  let pore = 1.0 - smoothstep(0.0, 0.32, worley(s));
  let fine = worley(p / 0.00018);
  return -pore * 0.00004 + fine * 0.000012;
}

// Bump the normal by the micro relief (finite differences along the surface).
fn skin_detail(n: vec3f, p: vec3f, strength: f32) -> vec3f {
  let e = 0.00006;
  let t = normalize(select(cross(n, vec3f(0.0, 1.0, 0.0)), cross(n, vec3f(1.0, 0.0, 0.0)), abs(n.y) > 0.9));
  let b = cross(n, t);
  let h0 = skin_height(p);
  let ht = skin_height(p + t * e);
  let hb = skin_height(p + b * e);
  let g = vec2f(ht - h0, hb - h0) / e * strength;
  return normalize(n - t * g.x - b * g.y);
}

struct MainOut {
  @location(0) color: vec4f,   // everything but blurred skin diffuse
  @location(1) irr: vec4f,     // skin diffuse irradiance, a = skin mask
  @location(2) albedo: vec4f,  // skin albedo, applied after the scatter
}

fn eye_index(p: vec3f) -> u32 {
  if (mat.tint.w < 1.5) { return 0u; }
  let d0 = distance(p, mat.eyes[0].center.xyz);
  let d1 = distance(p, mat.eyes[1].center.xyz);
  return select(0u, 1u, d1 < d0);
}

fn eye_uv(e: Eye, d: vec3f) -> vec2f {
  let a = e.axis.xyz;
  let th = acos(clamp(dot(d, a), -1.0, 1.0));
  let perp = d - a * dot(d, a);
  let pl = length(perp);
  var cs = vec2f(1.0, 0.0);
  if (pl > 1e-5) {
    let q = perp / pl;
    // Solve q = c e1 + s e2 for (c, s) (least squares on the fitted basis).
    let e1 = e.e1.xyz;
    let e2 = e.e2.xyz;
    let a11 = dot(e1, e1); let a12 = dot(e1, e2); let a22 = dot(e2, e2);
    let b1 = dot(q, e1); let b2 = dot(q, e2);
    let det = a11 * a22 - a12 * a12;
    cs = normalize(vec2f(a22 * b1 - a12 * b2, a11 * b2 - a12 * b1) / det);
  }
  let r = e.axis.w * th;
  return e.uv.xy + cs * r * e.uv.zw;
}

@fragment
fn fs_main(i: VOut, @builtin(front_facing) ff: bool) -> MainOut {
  var o: MainOut;
  let tex = textureSample(t_base, s_mat, i.uv);
  let r = role();
  var alpha = tex.a * mat.color.a;
  if (r == ROLE_STRAND) { alpha = i.tan.w; }
  alpha = sheer_alpha(alpha, i);
  if (!alpha_keep(alpha, i.clip.xy, fiber_seed(i))) { discard; }
  var n = normalize(i.nrm);
  if (!ff) { n = -n; }
  let v = normalize(frame.cam_pos.xyz - i.world);
  var albedo = tex.rgb * mat.color.rgb;
  let orm = textureSample(t_orm, s_mat, i.uv);
  var rough = clamp(mat.p0.x * orm.g, 0.03, 1.0);
  var ao_tex = mix(1.0, textureSample(t_occ, s_mat, i.uv).r, mat.p1.z);
  let ao_ss = screen_ao(i.clip.xy);
  let ao = ao_tex * ao_ss;
  let tn = textureSample(t_normal, s_mat, i.uv).xyz * 2.0 - 1.0;
  let nmap = vec3f(tn.xy * mat.p1.y, tn.z);
  // Hair passes on light by its fibers' color (blond deep, black hardly):
  // light reaching skin or cloth through hair crossed the hair's fibers
  // (taken as zero here, blond hair's shadow on the cheek was a dark,
  // hard patch).
  var fwd = frame.shadow2.y;
  // From the fiber's own color (extra.w takes the scatter gain back out):
  // light hair passes light on, dark hair absorbs it.
  if (r == ROLE_STRAND) { fwd = sqrt(clamp(dot(i.nrm * i.extra.w, vec3f(0.3333)), 0.0, 1.0)); }
  let sh = shadow_at(i.world, n, i.clip.xy, fwd);
  let nboxes = u32(frame.env.w);

  if (r == ROLE_SKIN) {
    n = perturb(n, i.tan, i.world, i.uv, nmap);
    // Micro relief: full on skin, fading on lips (red, little green).
    let lip = smoothstep(0.08, 0.2, albedo.r - albedo.g * 1.25);
    let ns = skin_detail(n, i.world, mix(1.0, 0.25, lip));
    let nov = max(dot(ns, v), 1e-4);
    let f0 = vec3f(0.04 * mat.p0.z);
    var diffuse = vec3f(0.0);
    var spec = vec3f(0.0);
    for (var k = 0u; k < nboxes; k++) {
      let b = frame.boxes[k];
      let l = b.dir.xyz;
      var vis = box_visible(k, sh, ao);
      // The key up close (lashes on the lid, a nostril's rim): finer than
      // the shadow map.
      if (k == 0u) { vis *= screen_contact(i.clip.xy); }
      let nol = dot(n, l);
      diffuse += b.irradiance.rgb * area_nol(nol, b.dir.w) * vis;
      // Transmission through thin parts (ears, nostrils), as
      // KHR_materials_diffuse_transmission has it: the factor times the
      // back side's cosine (zero at the terminator, so it hands over from
      // the front's light without a step), through the tissue's thickness,
      // for the share of the key the tissue itself blocks (1 - vis). A
      // flat 0.3 - NoL, doubled, gave skin turning from the key 6x its
      // direct light at the terminator, and its own surface the nearest
      // to the light (0 mm) took it all: a hard light band across the far
      // cheek and jaw, cut where the map's nearest surface switched to the
      // nose or cheekbone (the renders' cel-shaded look).
      if (b.irradiance.w > 0.5) {
        let back = max(-nol, 0.0);
        diffuse += b.irradiance.rgb * skin_transmittance(sh.thickness) * back * mat.p2.z
          * sh.hair * (1.0 - sh.vis);
      }
    }
    diffuse += sh_irradiance(n) * PI * ao_multi(ao, albedo);
    // Specular: the studio (boxes included) prefiltered, two lobes, on the
    // micro-relief normal.
    let r1 = reflect(-v, ns);
    let so = spec_occ(nov, ao, rough);
    let key_occ = mix(1.0, sh.vis * sh.hair, clamp(dot(r1, frame.boxes[0].dir.xyz) * 2.0, 0.0, 1.0));
    spec += (0.85 * env_spec(r1, rough * 0.75) * env_brdf(f0, rough * 0.75, nov) +
             0.15 * env_spec(r1, min(rough * 1.3, 1.0)) * env_brdf(f0, min(rough * 1.3, 1.0), nov)) * so * key_occ;
    let kd = 1.0 - env_brdf(f0, rough, nov).r;
    if (DEBUG != 0u) {
      var dv = albedo;
      if (DEBUG == 2u) { dv = vec3f(ao_ss); }
      if (DEBUG == 3u) { dv = vec3f(sh.vis * sh.hair); }
      if (DEBUG == 4u) { dv = diffuse / PI * 0.25; }
      if (DEBUG == 6u) { dv = spec * 4.0; }
      o.color = vec4f(dv, 1.0);
      o.irr = vec4f(0.0);
      o.albedo = vec4f(0.0);
      return o;
    }
    // Post-scatter albedo: the scatter blurs the light only, the albedo
    // applies after it, whole. The albedo is photographed skin, which
    // already shows its light scattered: split around the blur (sqrt
    // before and after), half its detail was blurred a second time (renders
    // 19-29% under their photos in the 1.5-4 mm band).
    o.color = vec4f(spec, 1.0);
    o.irr = vec4f(diffuse / PI * kd, 1.0);
    o.albedo = vec4f(albedo, 1.0);
    return o;
  }

  if (r == ROLE_EYE) {
    let e = mat.eyes[eye_index(i.world)];
    let c = e.center.xyz;
    let rad = e.center.w;
    let a = e.axis.xyz;
    let d = normalize(i.world - c);
    let cos_th = dot(d, a);
    // Limbus: the iris radius the texture paints (texture-radius units,
    // read off it on load; anatomical 5.85 mm on a 12 mm eye is 0.155).
    let limbus_r = e.e1.w;
    let th_l = limbus_r / e.axis.w;
    let th = acos(clamp(cos_th, -1.0, 1.0));
    let in_cornea = smoothstep(th_l * 1.06, th_l * 0.97, th);
    // Cornea: a sphere more curved than the eyeball (radius 7.8 mm for an
    // 11.7 mm iris) meeting the limbus circle; its normal at the point's
    // distance from the axis tilts up to ~48 deg at the limbus.
    let r_l = rad * sin(th_l);
    let r_c = r_l * (7.8 / 5.85);
    let radial = d - a * cos_th;
    let rho = length(radial) * rad;
    let rdir = radial / max(length(radial), 1e-6);
    let n_cornea = normalize(rdir * min(rho, r_c * 0.999) + a * sqrt(max(r_c * r_c - rho * rho, 0.0)));
    let nc = normalize(mix(d, n_cornea, in_cornea));
    var uv = i.uv;
    var iris_w = 0.0;
    if (in_cornea > 0.0) {
      // Refract the view ray into the anterior chamber, hit the iris plane
      // (the limbus plane, the iris slightly recessed).
      let t = refract(-v, nc, 1.0 / 1.336);
      let plane = c + a * (rad * cos(th_l) - 0.0006);
      let denom = dot(t, a);
      if (denom < -1e-3) {
        let s = dot(plane - i.world, a) / denom;
        let q = i.world + t * max(s, 0.0);
        let dq = normalize(q - c);
        uv = mix(i.uv, eye_uv(e, dq), in_cornea);
        iris_w = in_cornea;
      }
    }
    var col = textureSample(t_base, s_mat, uv).rgb * mat.color.rgb;
    let nov = max(dot(nc, v), 1e-4);
    var lit = vec3f(0.0);
    for (var k = 0u; k < nboxes; k++) {
      let b = frame.boxes[k];
      let l = b.dir.xyz;
      let vis = box_visible(k, sh, ao);
      // Iris lit through the cornea (flat-ish plane facing the axis), the
      // sclera as the ball (unwrapped: the photo's eye pixels already carry
      // the socket's shade, and wrapped light lit the whites 1.3x the
      // photo's against the skin); the key shadowed by the lids and lashes
      // up close too.
      let nd = normalize(mix(d, a, iris_w * 0.7));
      var cv = vis;
      if (k == 0u) { cv *= screen_contact(i.clip.xy); }
      lit += b.irradiance.rgb * area_nol(dot(nd, l), b.dir.w) * cv;
    }
    // The lids' soft occlusion along the opening (finer than the shadow
    // map resolves): screen AO on direct light too.
    lit *= mix(1.0, ao_ss, 0.85);
    lit += sh_irradiance(d) * PI * ao;
    var color = col * lit / PI;
    // Wet cornea / tear film: sharp reflection of the studio.
    let rr = reflect(-v, nc);
    let f = f_schlick(vec3f(0.025), nov);
    // Hair in front of the eye hides the key's reflection; the opaque
    // shadow map does not: at the cornea it is the lid's own edge, a few
    // texels away, and it cut the catchlights off every eye.
    let key_occ = mix(1.0, sh.hair, clamp(dot(rr, frame.boxes[0].dir.xyz) * 2.0, 0.0, 1.0));
    // Mirror reflection: occluded only as a sharp lobe is (Lagarde), not by
    // the socket's diffuse AO.
    color += env_spec(rr, 0.04) * f * spec_occ(nov, ao_ss, 0.04) * key_occ;
    if (DEBUG == 3u) { color = vec3f(sh.vis, sh.hair, key_occ); }
    if (DEBUG == 5u) { color = env_spec(rr, 0.04) * 0.15; }
    o.color = vec4f(color, 1.0);
    o.irr = vec4f(0.0);
    o.albedo = vec4f(0.0);
    return o;
  }

  if (r == ROLE_STRAND) {
    // Fiber scattering (Marschner R/TT/TRT, Karis' real-time approximation).
    let t = normalize(i.tan.xyz);
    // The drawn color stands for many scatterings through the volume; the
    // fiber's own (absorbing) color tints light that crosses fibers.
    let base = i.nrm;
    let own = min(base * i.extra.w, vec3f(1.0));
    var color = vec3f(0.0);
    let shift = 0.035;
    // Ambient visibility inside the hair volume (precomputed per guide point).
    // The volume's ambient visibility was traced with opaque fibers;
    // translucent (light) fibers let part of it through.
    let hao = mix(i.uv.y, 1.0, fwd * fwd);
    let bn = normalize(i.extra.xyz);
    // Longitudinal width of the fiber lobes (~5-12 deg), not surface roughness.
    let hr = clamp(mat.p0.x * 0.4, 0.12, 0.45);
    let r2 = hr * hr;
    for (var k = 0u; k < nboxes; k++) {
      let b = frame.boxes[k];
      let l = b.dir.xyz;
      // Light reaching the fiber's open side (bent normal), wrapped; light
      // fibers pass it on through the hair as far as they transmit (blond
      // locks wedged against a shoulder went black from the far side).
      let open = mix(clamp((dot(bn, l) + 0.35) / 1.35, 0.0, 1.0), 1.0, fwd * fwd);
      // The key's shadow maps see the head; a fill has none, so hair facing
      // away from it (the back of the head, from a fill in front) took its
      // lobes through the skull: the fill reaches as far as the hair opens
      // toward it.
      let vis = box_visible(k, sh, open);
      // A softbox's size widens the lobes: a disk of angular radius r spreads
      // the longitudinal angle's sine by a variance of about sin(r)^2 / 4
      // (taken as a point at its center, a 55 degree box lit a thin line).
      let area = 0.25 * sin(b.dir.w) * sin(b.dir.w);
      let sl = dot(t, l);
      let sv = dot(t, v);
      let cos_td = cos(0.5 * abs(asin(clamp(sv, -1.0, 1.0)) - asin(clamp(sl, -1.0, 1.0))));
      let lp = l - sl * t;
      let vp = v - sv * t;
      let cos_phi = dot(lp, vp) * inverseSqrt(dot(lp, lp) * dot(vp, vp) + 1e-4);
      let cos_half = sqrt(clamp(0.5 + 0.5 * cos_phi, 0.0, 1.0));
      var s = vec3f(0.0);
      // R
      let br = area + r2;
      let mr = exp(-0.5 * pow(sl + sv + 2.0 * shift, 2.0) / br) / sqrt(2.0 * PI * br);
      let fr = f_schlick(vec3f(0.0465), sqrt(clamp(0.5 + 0.5 * dot(l, v), 0.0, 1.0))).r;
      s += vec3f(mr * 0.25 * cos_half * fr);
      // TT
      let btt = area + r2 * 0.5;
      let mtt = exp(-0.5 * pow(sl + sv - shift, 2.0) / btt) / sqrt(2.0 * PI * btt);
      let np = 1.19 / cos_td + 0.36 * cos_td;
      let aa = 1.0 / np;
      let h = cos_half * (1.0 + aa * (0.6 - 0.8 * cos_phi));
      let ftt = f_schlick(vec3f(0.0465), cos_td * sqrt(clamp(1.0 - h * h, 0.0, 1.0))).r;
      let fp = (1.0 - ftt) * (1.0 - ftt);
      let tp = pow(max(own, vec3f(1e-4)), vec3f(sqrt(clamp(1.0 - h * h * aa * aa, 0.0, 1.0)) / (2.0 * cos_td)));
      let ntt = exp(-3.65 * cos_phi - 3.98);
      s += mtt * ntt * fp * tp;
      // TRT
      let btrt = area + r2 * 2.0;
      let mtrt = exp(-0.5 * pow(sl + sv - 4.0 * shift, 2.0) / btrt) / sqrt(2.0 * PI * btrt);
      let ftrt = f_schlick(vec3f(0.0465), cos_td * 0.5).r;
      let fptrt = (1.0 - ftrt) * (1.0 - ftrt) * ftrt;
      let tptrt = pow(max(own, vec3f(1e-4)), vec3f(0.8 / cos_td));
      let ntrt = exp(17.0 * cos_phi - 16.78);
      s += mtrt * ntrt * fptrt * tptrt;
      // Multiple scattering inside the hair volume (soft, colored, attenuated by depth).
      // Multiple scattering inside the volume: colored, soft, dimmed with the
      // depth the light travels through hair (deep shadow).
      let ms = base * (0.55 + 0.45 * sqrt(clamp(1.0 - sl * sl, 0.0, 1.0))) / PI;
      // Light that crossed n fibers to get here is tinted by the fiber color
      // n times (deep hair turns darker and more saturated): n from the
      // deep shadow's transmittance through translucent fibers.
      var tint = vec3f(1.0);
      if (b.irradiance.w > 0.5) {
        let layers = min(-log(max(sh.hair, 1e-3)) / max(1.0 - fwd, 0.05), 3.0);
        tint = pow(max(own, vec3f(1e-3)), vec3f(0.5 * layers));
      }
      color += b.irradiance.rgb * (s * vis + ms * tint * mix(0.12, 1.0, vis) * open * mix(hao, 1.0, vis));
    }
    let nf = normalize(v - t * dot(v, t));
    // Ambient deep in the volume crossed fibers too (layers from visibility).
    let amb_layers = min(-log(max(i.uv.y, 1e-3)) * 2.0, 3.0);
    color += base * pow(max(own, vec3f(1e-3)), vec3f(0.5 * amb_layers)) * sh_irradiance(bn) * hao * ao_ss;
    // Sheen: the studio reflected along the fibers (primary lobe, colorless).
    let rr = reflect(-v, nf);
    color += env_spec(rr, hr) * 0.06 * hao * pow(1.0 - abs(dot(t, rr)), 2.0);
    o.color = vec4f(color, 1.0);
    o.irr = vec4f(0.0);
    o.albedo = vec4f(0.0);
    return o;
  }

  // Cards, lashes, plain PBR.
  // Uniform condition (a normal map is bound): perturb takes screen
  // derivatives, which WebGPU allows only in uniform control flow.
  if (mat.p1.y > 0.0 && r == ROLE_PBR) {
    n = perturb(n, i.tan, i.world, i.uv, nmap);
  }
  let metal = mat.p0.y * orm.b;
  let f0 = mix(vec3f(0.04 * mat.p0.z), albedo, metal);
  let dif = albedo * (1.0 - metal);
  let nov = max(dot(n, v), 1e-4);
  var color = vec3f(0.0);
  for (var k = 0u; k < nboxes; k++) {
    let b = frame.boxes[k];
    let l = b.dir.xyz;
    let vis = box_visible(k, sh, ao);
    let nol = dot(n, l);
    var wrap = area_nol(nol, b.dir.w);
    if (r == ROLE_CARD || r == ROLE_LASH) { wrap = clamp(nol * 0.5 + 0.5, 0.0, 1.0); }
    // Specular comes from the prefiltered studio below (the boxes are in it).
    color += b.irradiance.rgb * dif / PI * wrap * vis;
  }
  color += dif * sh_irradiance(n) * ao_multi(ao, dif);
  let rr = reflect(-v, n);
  // Anisotropic highlight (KHR_materials_anisotropy, rotation 0: roughness
  // raised along the tangent), lit as the Khronos sample viewer does: the
  // prefiltered studio along the normal bent toward the one the view sees
  // across the tangent.
  var rn = n;
  if (mat.p2.w > 0.0 && r == ROLE_PBR) {
    let tf = tangent_frame(n, i.tan, i.world, i.uv);
    let at = normalize(tf.t - n * dot(n, tf.t) + vec3f(1e-6));
    let an = cross(cross(at, v), at);
    let bend = 1.0 - mat.p2.w * (1.0 - rough);
    let b2 = bend * bend;
    rn = normalize(mix(an, n, b2 * b2) + n * 1e-4);
  }
  color += env_spec(reflect(-v, rn), rough) * env_brdf(f0, rough, nov) * spec_occ(nov, ao, rough);
  // Fiber sheen (KHR_materials_sheen): the layer under it loses what the
  // sheen reflects (its albedo scaling), the sheen takes the studio at its
  // own roughness.
  let sheen_c = mat.sheen.rgb;
  let sheen_max = max(max(sheen_c.r, sheen_c.g), sheen_c.b);
  if (sheen_max > 0.0 && r == ROLE_PBR) {
    let sr = mat.sheen.w;
    let e = sheen_albedo(nov, sr);
    color = color * (1.0 - sheen_max * e) + env_spec(rr, sr) * sheen_c * e * spec_occ(nov, ao, sr);
  }
  if (mat.p2.x > 0.0) {
    // Clearcoat (wet teeth/tongue).
    let fc = f_schlick(vec3f(0.04), nov) * mat.p2.x;
    color = color * (1.0 - fc) + env_spec(rr, mat.p2.y) * fc * spec_occ(nov, ao, mat.p2.y);
  }
  o.color = vec4f(color, 1.0);
  o.irr = vec4f(0.0);
  o.albedo = vec4f(0.0);
  return o;
}
