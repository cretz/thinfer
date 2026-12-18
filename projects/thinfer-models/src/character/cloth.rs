//! Cloth draping: a garment's layer settled as cloth hangs. A cut garment
//! is the body's skin pushed out (a skirt a tube flared into a cone): it
//! stands where it was cut, smooth, its hem a perfect ring. Real cloth
//! hangs from where it is held (a waistband), barely stretches, and bends
//! easily; under its own weight a flared skirt's sides fall toward straight
//! down, the hem's extra length has nowhere to go but out of the surface,
//! and it buckles into the soft vertical folds a skirt hangs in, resting
//! over the hips and the seat on the way down.
//!
//! Solved as position-based dynamics (Muller et al. 2007; XPBD, Macklin,
//! Muller, Chentanez 2016, without compliance: the cloth's edges keep their
//! cut lengths), the cheap solver games run per frame: each step moves the
//! free points under gravity, keeps every edge's length (Gauss-Seidel over
//! the edges) and pushes points out of the body. Fixed steps and passes, so
//! its cost is bounded by the mesh alone.

use crate::anny::geom::{TriBvh, V3, add, dot, norm, scale, sub};

/// Gravity (m/s^2), down the rest body's z.
const G: f64 = 9.81;
/// Simulated time step (s) and steps: two seconds, long past a skirt's
/// swing settling (a hinged panel the length of a skirt swings at about a
/// second a period and the solve's damping stops it within a few).
const DT: f64 = 1.0 / 120.0;
const STEPS: usize = 240;
/// Passes over the edges per step.
const PASSES: usize = 8;
/// The share of its speed a point keeps per step: the solve is after the
/// cloth at rest, not its swing on the way, so the motion is damped hard
/// (half its speed gone in about a tenth of a second).
const KEEP: f64 = 0.95;

/// Cotton lawn's bending rigidity (N m): 0.03 gf cm^2/cm by the Kawabata
/// bending tester (KES-FB2), a bending length (`(B / w g)^(1/3)`, Peirce)
/// of about 1.5 cm at its 0.08 kg/m^2. A garment's own when it gives none.
pub const LAWN_BEND: f64 = 0.03 * GF_CM2_PER_CM;
/// One gf cm^2/cm (the KES bending unit) in N m.
pub const GF_CM2_PER_CM: f64 = 9.80665e-3 * 1e-4 / 1e-2;

/// The body the cloth rests on: its skin (points, outward normals, triangles).
pub struct Collider<'a> {
    bvh: TriBvh<'a>,
    normals: &'a [V3],
    tris: &'a [[u32; 3]],
}

impl<'a> Collider<'a> {
    pub fn new(points: &'a [V3], normals: &'a [V3], tris: &'a [[u32; 3]]) -> Collider<'a> {
        Collider {
            bvh: TriBvh::new(points, tris),
            normals,
            tris,
        }
    }

    /// How far (m) `q` is outside the skin (< 0 inside) and the skin's
    /// outward normal there.
    pub fn outside(&self, q: V3) -> (f64, V3) {
        let hit = self.bvh.nearest(q);
        let t = self.tris[hit.tri as usize];
        let (mut at, mut n) = ([0.0; 3], [0.0; 3]);
        for (&v, &w) in t.iter().zip(&hit.bary) {
            at = add(at, scale(self.bvh.verts()[v as usize], w));
            n = add(n, scale(self.normals[v as usize], w));
        }
        let n = scale(n, 1.0 / norm(n).max(1e-12));
        (dot(sub(q, at), n), n)
    }

    /// How far (m) `q` is outside the skin, and how far the skin's point
    /// nearest it has moved since the skin was at `before` (its points).
    fn moved(&self, q: V3, before: &[V3]) -> (f64, V3) {
        let hit = self.bvh.nearest(q);
        let t = self.tris[hit.tri as usize];
        let (mut at, mut n, mut d) = ([0.0; 3], [0.0; 3], [0.0; 3]);
        for (&v, &w) in t.iter().zip(&hit.bary) {
            let x = self.bvh.verts()[v as usize];
            at = add(at, scale(x, w));
            n = add(n, scale(self.normals[v as usize], w));
            d = add(d, scale(sub(x, before[v as usize]), w));
        }
        let n = scale(n, 1.0 / norm(n).max(1e-12));
        (dot(sub(q, at), n), d)
    }
}

/// Time (s) a clip's cloth settles in its first pose before the clip runs:
/// it starts hung there (damped, as the still drape is), not as skinned.
const SETTLE: f64 = 0.5;

/// A sheet of cloth: one particle per place, its edges at their cut
/// lengths, its bending hinges, and each free particle's tether to what
/// holds the sheet.
struct Sheet {
    /// Each vertex's particle.
    particle: Vec<usize>,
    p: Vec<V3>,
    v: Vec<V3>,
    /// Held particles: moved by the caller (pinned), not by the solve.
    fixed: Vec<bool>,
    /// The particles as cut (lengths, masses and bending are the cut's).
    cut: Vec<V3>,
    edges: Vec<(usize, usize, f64)>,
    /// Edges resist stretching only (the pattern has more length than the
    /// cloth lies in: it falls and folds).
    slack: bool,
    tether: Vec<(usize, f64)>,
    welded: Vec<[usize; 3]>,
    at: Vec<[u32; 3]>,
    inv_mass: Vec<f64>,
    hinges: Vec<Hinge>,
    lambda: Vec<[f64; 3]>,
    /// The mesh's mean edge: particles further apart on the cut keep at
    /// least this far apart (self-contact).
    apart: f64,
    pairs: Vec<(usize, usize)>,
    /// Particles the wind reaches (nothing upwind of them).
    open: Vec<bool>,
    areal: f64,
}

/// What the cloth moves among during a step.
struct Surround<'a, 'b> {
    body: &'a Collider<'b>,
    /// How far the cloth keeps off the body (m).
    clear: f64,
    /// Up (unit): gravity pulls the other way, the floor lies across it.
    up: V3,
    /// The floor's height along `up`.
    floor: f64,
    /// The air's velocity (m/s).
    air: V3,
    /// The share of its speed a point keeps per step.
    keep: f64,
    /// The air also drags on the cloth's own motion (a moving character's
    /// cloth); without it only the wind pushes, where it reaches.
    drag: bool,
    /// The body's points at the step's start, when it moves during the
    /// step: cloth the skin reaches (inside it, or nearer than `clear`, as
    /// it now is) moves with the skin under it (a leg stepping forward
    /// carries the trouser leg on it, not through it).
    moved_from: Option<&'a [V3]>,
    /// Other garments' surfaces the cloth keeps `gap` off, on the side
    /// each point lay at rest, where it is within one of its edges of them
    /// (a step moves a point far less than that: what is further is
    /// another part of the garment, not this one's contact).
    shells: &'a [Shell<'b>],
    gap: f64,
}

/// Another garment's surface, and per particle whether the cloth stays
/// outside it (else inside).
struct Shell<'a> {
    surface: Collider<'a>,
    outside: &'a [bool],
}

impl Sheet {
    /// The sheet of `positions` (`tris`), free where every vertex at a
    /// place is `free`. `rest`: the cloth as cut (its edges at least that
    /// long, resisting only stretch), `None` as it lies.
    fn new(
        positions: &[V3],
        rest: Option<&[V3]>,
        tris: &[[u32; 3]],
        free: &[bool],
        areal: f64,
        bend: f64,
    ) -> Sheet {
        let (particle, p) = weld(positions);
        let mut moves = vec![true; p.len()];
        for (&i, &f) in particle.iter().zip(free) {
            moves[i] &= f;
        }
        let fixed: Vec<bool> = moves.iter().map(|m| !m).collect();
        // The edges, at their cut lengths: as the cloth lies, or longer where
        // its pattern has more (`rest`: slack, it hangs).
        let cut = p.clone();
        let slack = rest.is_some();
        let pattern = rest.map(|r| {
            let mut q = p.clone();
            for (&i, x) in particle.iter().zip(r) {
                q[i] = *x;
            }
            q
        });
        let mut edges: Vec<(usize, usize, f64)> = Vec::new();
        let mut seen: std::collections::HashSet<(usize, usize)> = Default::default();
        for t in tris {
            for k in 0..3 {
                let (a, b) = (particle[t[k] as usize], particle[t[(k + 1) % 3] as usize]);
                if a == b || !seen.insert((a.min(b), a.max(b))) {
                    continue;
                }
                let lies = norm(sub(cut[a], cut[b]));
                let len = pattern
                    .as_ref()
                    .map_or(lies, |q| lies.max(norm(sub(q[a], q[b]))));
                edges.push((a, b, len));
            }
        }
        // Long-range tethers: each free particle's nearest held one and its
        // distance along the cloth to it (shortest path over the edges), a
        // bound it may never move past. Cloth stretched by a load the passes
        // do not carry up to the waistband in time (the wind's push) is kept
        // its length.
        let mut tether: Vec<(usize, f64)> = (0..p.len())
            .map(|i| (i, if fixed[i] { 0.0 } else { f64::INFINITY }))
            .collect();
        {
            let mut near: Vec<Vec<(usize, f64)>> = vec![Vec::new(); p.len()];
            for &(a, b, rest) in &edges {
                near[a].push((b, rest));
                near[b].push((a, rest));
            }
            let mut heap: std::collections::BinaryHeap<(std::cmp::Reverse<u64>, usize)> = (0..p
                .len())
                .filter(|&i| fixed[i])
                .map(|i| (std::cmp::Reverse(0), i))
                .collect();
            while let Some((std::cmp::Reverse(d), i)) = heap.pop() {
                let d = f64::from_bits(d);
                if d > tether[i].1 {
                    continue;
                }
                for &(j, len) in &near[i] {
                    let e = d + len;
                    if e < tether[j].1 {
                        tether[j] = (tether[i].0, e);
                        // Non-negative floats order as their bits.
                        heap.push((std::cmp::Reverse(e.to_bits()), j));
                    }
                }
            }
        }
        let welded: Vec<[usize; 3]> = tris
            .iter()
            .map(|t| t.map(|v| particle[v as usize]))
            .filter(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2])
            .collect();
        // Each particle's mass: its share (a third) of its triangles' cloth,
        // as cut. Bending is resisted against it (gravity pulls every point
        // alike, its weight against the cloth's rigidity sets the folds).
        let mut inv_mass = vec![0.0; p.len()];
        for t in &welded {
            let a = 0.5
                * norm(crate::anny::geom::cross(
                    sub(cut[t[1]], cut[t[0]]),
                    sub(cut[t[2]], cut[t[0]]),
                ));
            for &i in t {
                inv_mass[i] += areal * a / 3.0;
            }
        }
        for (w, &f) in inv_mass.iter_mut().zip(&fixed) {
            *w = if f || *w <= 0.0 { 0.0 } else { 1.0 / *w };
        }
        let hinges: Vec<Hinge> = hinges(&cut, &welded, bend)
            .into_iter()
            .filter(|h| h.at.iter().any(|&i| !fixed[i]))
            .collect();
        let lambda = vec![[0.0; 3]; hinges.len()];
        // Self-contact: cloth does not pass through itself, and a fold is no
        // tighter than the mesh can draw (folded flat, flattened between the
        // legs by the wind, it creased into one-triangle ridges). Particles
        // farther apart on the cut cloth than its mean edge (the mesh's
        // resolution) keep at least that far apart.
        let apart = edges.iter().map(|e| e.2).sum::<f64>() / edges.len().max(1) as f64;
        let at: Vec<[u32; 3]> = welded.iter().map(|t| t.map(|i| i as u32)).collect();
        let n = p.len();
        Sheet {
            particle,
            v: vec![[0.0; 3]; n],
            fixed,
            cut,
            edges,
            slack,
            tether,
            welded,
            at,
            inv_mass,
            hinges,
            lambda,
            apart,
            pairs: Vec::new(),
            open: vec![true; n],
            areal,
            p,
        }
    }

    /// Substeps a step of `dt` needs in air `air`: the wind's push may
    /// move the cloth no more than its clearance in one (pressed onto the
    /// legs, a step's push carried it past them and the projection back
    /// out tore it round them).
    fn substeps(&self, air: V3, clear: f64, dt: f64) -> usize {
        let most = norm(crate::character::wind::Wind::fabric_push(
            air,
            scale(air, 1.0 / norm(air).max(1e-12)),
            self.areal,
        ));
        (dt * (most / clear.max(1e-4)).sqrt()).ceil().max(1.0) as usize
    }

    /// One step of `dt`. `look`: find again where the wind reaches.
    fn step(&mut self, s: &Surround<'_, '_>, dt: f64, look: bool) {
        let Sheet {
            p,
            v,
            fixed,
            cut,
            edges,
            slack,
            tether,
            welded,
            at,
            inv_mass,
            hinges,
            lambda,
            apart,
            pairs,
            open,
            areal,
            ..
        } = self;
        let (apart, slack, areal) = (*apart, *slack, *areal);
        let (body, clear, up, floor) = (s.body, s.clear, s.up, s.floor);
        let before = p.clone();
        if let Some(from) = s.moved_from {
            for (q, &f) in p.iter_mut().zip(fixed.iter()) {
                if f {
                    continue;
                }
                let (out, d) = body.moved(*q, from);
                if out < clear {
                    *q = add(*q, d);
                }
            }
        }
        let windy = norm(s.air) > 0.0;
        // Where the wind reaches: points with nothing upwind of them, body
        // or cloth (the back of a skirt is in the body's lee; pushed there
        // too, the wind lifted it through the legs).
        if windy && look {
            let upwind = scale(s.air, -1.0 / norm(s.air).max(1e-12));
            let cloth = TriBvh::new(p, at);
            for (i, q) in p.iter().enumerate() {
                let from = add(*q, scale(upwind, WELD));
                open[i] = fixed[i]
                    || (body.bvh.ray(from, upwind, f64::INFINITY).is_none()
                        && cloth.ray(from, upwind, f64::INFINITY).is_none());
            }
        }
        // The air's push on the cloth, along its normal where it is now.
        let normal = if windy || s.drag {
            particle_normals(p, welded)
        } else {
            Vec::new()
        };
        for (i, ((q, vel), &f)) in p.iter_mut().zip(v.iter_mut()).zip(fixed.iter()).enumerate() {
            if f {
                continue;
            }
            *vel = sub(*vel, scale(up, G * dt));
            if s.drag {
                // Air at rest drags on the cloth's own motion; the wind
                // moves only what it reaches. The drag never more than
                // stops the cloth across the air (a light fabric's drag
                // over a step overshot it).
                let n = scale(normal[i], 1.0 / norm(normal[i]).max(1e-12));
                let rel = sub(if open[i] { s.air } else { [0.0; 3] }, *vel);
                let push = crate::character::wind::Wind::fabric_push(rel, n, areal);
                let across = dot(rel, n).abs();
                let dv = scale(push, dt);
                let along = norm(dv);
                *vel = add(
                    *vel,
                    scale(dv, if along > across { across / along } else { 1.0 }),
                );
            } else if windy && open[i] {
                let n = scale(normal[i], 1.0 / norm(normal[i]).max(1e-12));
                let push = crate::character::wind::Wind::fabric_push(sub(s.air, *vel), n, areal);
                *vel = add(*vel, scale(push, dt));
            }
            *q = add(*q, scale(*vel, dt));
        }
        let ground = |q: &mut V3| {
            let h = dot(*q, up);
            if h < floor + clear {
                *q = add(*q, scale(up, floor + clear - h));
            }
        };
        // Each point's contact: the skin's tangent plane nearest it, held in
        // every pass (the edges, solved after a single projection out of
        // the body, pulled the cloth back into it and round the legs).
        let contact: Vec<Option<(V3, f64)>> = p
            .iter()
            .zip(fixed.iter())
            .map(|(q, &f)| {
                (!f).then(|| {
                    let (out, n) = body.outside(*q);
                    (n, dot(*q, n) - out + clear)
                })
            })
            .collect();
        // The other garments' tangent planes near each point, as
        // `dot(q, n) >= least`.
        let layered: Vec<Vec<(V3, f64)>> = if s.shells.is_empty() {
            Vec::new()
        } else {
            p.iter()
                .zip(fixed.iter())
                .enumerate()
                .map(|(i, (q, &f))| {
                    if f {
                        return Vec::new();
                    }
                    s.shells
                        .iter()
                        .filter_map(|sh| {
                            let (out, n) = sh.surface.outside(*q);
                            if out.abs() > apart {
                                return None;
                            }
                            let side = if sh.outside[i] { 1.0 } else { -1.0 };
                            Some((scale(n, side), side * (dot(*q, n) - out) + s.gap))
                        })
                        .collect()
                })
                .collect()
        };
        lambda.iter_mut().for_each(|l| *l = [0.0; 3]);
        // The pairs near enough to meet this step (a step moves a point far
        // less than half an edge).
        let search = 1.5 * apart;
        pairs.clear();
        {
            let cell = |q: &V3| q.map(|x| (x / search).floor() as i64);
            let mut grid: std::collections::HashMap<[i64; 3], Vec<usize>> = Default::default();
            for (i, q) in p.iter().enumerate() {
                grid.entry(cell(q)).or_default().push(i);
            }
            for (i, q) in p.iter().enumerate() {
                let c = cell(q);
                for dx in -1..=1 {
                    for dy in -1..=1 {
                        for dz in -1..=1 {
                            let Some(near) = grid.get(&[c[0] + dx, c[1] + dy, c[2] + dz]) else {
                                continue;
                            };
                            for &j in near {
                                if j > i
                                    && !(fixed[i] && fixed[j])
                                    && norm(sub(p[i], p[j])) < search
                                    && norm(sub(cut[i], cut[j])) > apart
                                {
                                    pairs.push((i, j));
                                }
                            }
                        }
                    }
                }
            }
        }
        for _ in 0..PASSES {
            for &(a, b, rest) in edges.iter() {
                let d = sub(p[b], p[a]);
                let len = norm(d);
                // Slack cloth (a pattern longer than it lies) takes up its
                // length by falling, not by pushing out: pressed shorter it
                // does not push back. Cloth cut as it lies keeps its shape
                // (a flared skirt's hem holds its width: one-sided, the
                // flare crumpled in to a column).
                if (slack && len <= rest) || len < 1e-12 {
                    continue;
                }
                let (wa, wb) = (
                    if fixed[a] { 0.0 } else { 1.0 },
                    if fixed[b] { 0.0 } else { 1.0 },
                );
                if wa + wb == 0.0 {
                    continue;
                }
                let fix = scale(d, (len - rest) / len / (wa + wb));
                p[a] = add(p[a], scale(fix, wa));
                p[b] = sub(p[b], scale(fix, wb));
            }
            // Bending (XPBD, the constraint linear in the points: one
            // projection is exact for its compliance).
            for (h, lam) in hinges.iter().zip(lambda.iter_mut()) {
                let c = (0..4).fold([0.0; 3], |s, j| add(s, scale(p[h.at[j]], h.k[j])));
                let soft = h.compliance / (dt * dt);
                let den: f64 = (0..4)
                    .map(|j| inv_mass[h.at[j]] * h.k[j] * h.k[j])
                    .sum::<f64>()
                    + soft;
                if den <= 0.0 {
                    continue;
                }
                let dl = scale(add(c, scale(*lam, soft)), -1.0 / den);
                *lam = add(*lam, dl);
                for j in 0..4 {
                    let i = h.at[j];
                    p[i] = add(p[i], scale(dl, inv_mass[i] * h.k[j]));
                }
            }
            for &(i, j) in pairs.iter() {
                let d = sub(p[j], p[i]);
                let len = norm(d);
                if len >= apart || len < 1e-12 {
                    continue;
                }
                let (wi, wj) = (
                    if fixed[i] { 0.0 } else { 1.0 },
                    if fixed[j] { 0.0 } else { 1.0 },
                );
                let fix = scale(d, (len - apart) / len / (wi + wj));
                p[i] = add(p[i], scale(fix, wi));
                p[j] = sub(p[j], scale(fix, wj));
            }
            for (q, c) in p.iter_mut().zip(&contact) {
                if let Some((n, least)) = c {
                    let under = least - dot(*q, *n);
                    if under > 0.0 {
                        *q = add(*q, scale(*n, under));
                    }
                    ground(q);
                }
            }
            for (q, planes) in p.iter_mut().zip(&layered) {
                for (n, least) in planes {
                    let under = least - dot(*q, *n);
                    if under > 0.0 {
                        *q = add(*q, scale(*n, under));
                    }
                }
            }
        }
        for i in 0..p.len() {
            let (a, reach) = tether[i];
            if fixed[i] || !reach.is_finite() {
                continue;
            }
            let d = sub(p[i], p[a]);
            let len = norm(d);
            if len > reach {
                p[i] = add(p[a], scale(d, reach / len));
            }
        }
        for ((q, &f), b) in p.iter_mut().zip(fixed.iter()).zip(&before) {
            if f {
                continue;
            }
            let (out, n) = body.outside(*q);
            if out < clear {
                *q = add(*q, scale(n, clear - out));
            }
            // On the ground it sticks (cloth on a floor holds by friction
            // against what little sideways pull the hanging cloth puts on
            // it): what lay there stays, the rest of the length folds
            // above it.
            if dot(*q, up) <= floor + clear {
                let lay = floor + clear;
                *q = if dot(*b, up) <= lay + WELD {
                    add(*b, scale(up, lay - dot(*b, up)))
                } else {
                    add(*q, scale(up, lay - dot(*q, up)))
                };
            }
        }
        for ((vel, q), b) in v.iter_mut().zip(p.iter()).zip(&before) {
            *vel = scale(sub(*q, *b), s.keep / dt);
        }
    }

    /// An edge `len` long, cut `rest` long, is torn: stretched a fifth
    /// past its cut, or past the mesh's mean edge (a sliver where a cut
    /// crossed near a vertex is a fraction of a millimeter: its ratio says
    /// nothing).
    fn tears(&self, len: f64, rest: f64) -> bool {
        len - rest > 0.2 * rest.max(self.apart)
    }

    /// The most any edge the solve moves is stretched past its cut (m),
    /// and how many are torn ([`Self::tears`]). Edges between held
    /// particles are left out: what holds them stretches them.
    fn strain(&self) -> (f64, usize) {
        let fixed = &self.fixed;
        self.edges
            .iter()
            .filter(|&&(a, b, _)| !(fixed[a] && fixed[b]))
            .fold((0.0, 0), |(over, torn), &(a, b, rest)| {
                let len = norm(sub(self.p[a], self.p[b]));
                (
                    over.max(len - rest),
                    torn + usize::from(self.tears(len, rest)),
                )
            })
    }

    /// Of the torn edges (with a free end): how many
    /// touch a held particle, and the lowest and highest height (rest z)
    /// they were cut at.
    fn torn_where(&self) -> (usize, f64, f64) {
        let fixed = &self.fixed;
        self.edges
            .iter()
            .filter(|&&(a, b, rest)| {
                !(fixed[a] && fixed[b]) && self.tears(norm(sub(self.p[a], self.p[b])), rest)
            })
            .fold(
                (0, f64::INFINITY, f64::NEG_INFINITY),
                |(held, lo, hi), &(a, b, _)| {
                    let z = 0.5 * (self.cut[a][2] + self.cut[b][2]);
                    (
                        held + usize::from(fixed[a] || fixed[b]),
                        lo.min(z),
                        hi.max(z),
                    )
                },
            )
    }

    /// Each vertex at its particle.
    fn vertices(&self) -> Vec<V3> {
        self.particle.iter().map(|&i| self.p[i]).collect()
    }
}

/// Settle the layer (`positions`, `tris`) as cloth hanging from its points
/// at or above `held` (z) under gravity, kept `clear` (m) off `body`, in
/// air moving at `air` (m/s) pushing on cloth of `areal` density (kg/m^2)
/// and bending rigidity `bend` (N m): stiff cloth (denim) holds broad folds,
/// light cloth (chiffon) falls into fine ones.
/// Points at one place (a UV seam splits a vertex) move as one.
/// `floor` (z): the ground it rests on (and holds to, by friction).
/// `rest`: the cloth as cut, its edges' lengths (a tee cut to the body's
/// surface, hung straight from the bust: the length over the hollows it
/// spans is slack, and folds); `None`, as it lies.
#[allow(clippy::too_many_arguments)]
pub fn drape(
    positions: &mut [V3],
    rest: Option<&[V3]>,
    tris: &[[u32; 3]],
    hangs: &[bool],
    held: f64,
    floor: f64,
    body: &Collider<'_>,
    clear: f64,
    air: V3,
    areal: f64,
    bend: f64,
) {
    // Free: what hangs below the waistband's hold. Held: what lies on the
    // body (a dress's bodice) and the hanging cloth's top, gathered by the
    // waistband.
    let free: Vec<bool> = positions
        .iter()
        .zip(hangs)
        .map(|(q, &h)| h && q[2] < held)
        .collect();
    let mut sheet = Sheet::new(positions, rest, tris, &free, areal, bend);
    let mut hung = vec![true; sheet.p.len()];
    for (&i, &h) in sheet.particle.iter().zip(hangs) {
        hung[i] &= h;
    }
    // What is held sits snug on the body (a waistband gathers the cloth
    // in to the waist: a skirt cut as a tube stood out from it in a ledge).
    for (q, &h) in sheet.p.iter_mut().zip(&hung) {
        if h && q[2] >= held {
            let (out, n) = body.outside(*q);
            if out > clear {
                *q = sub(*q, scale(n, out - clear));
            }
        }
    }
    let sub_n = sheet.substeps(air, clear, DT);
    let dt = DT / sub_n as f64;
    // The same damping per second at any substep.
    let around = Surround {
        body,
        clear,
        up: [0.0, 0.0, 1.0],
        floor,
        air,
        keep: KEEP.powf(1.0 / sub_n as f64),
        drag: false,
        moved_from: None,
        shells: &[],
        gap: 0.0,
    };
    for step in 0..STEPS * sub_n {
        sheet.step(&around, dt, step % sub_n == 0);
    }
    // How far the solve left the cloth from its cut (an edge stretched
    // well past it is cloth torn: too few passes, or caught on the body).
    let (p, cut, edges) = (&sheet.p, &sheet.cut, &sheet.edges);
    let stretch = edges
        .iter()
        .map(|&(a, b, rest)| norm(sub(p[a], p[b])) / rest.max(1e-9))
        .fold(1.0, f64::max);
    let torn_at: Vec<f64> = edges
        .iter()
        .filter(|&&(a, b, rest)| norm(sub(p[a], p[b])) > 1.2 * rest)
        .map(|&(a, b, _)| 0.5 * (cut[a][2] + cut[b][2]))
        .collect();
    let torn = torn_at.len();
    // The most any edge is stretched past its cut (m): a sliver's ratio
    // runs high on a fraction of a millimeter.
    let (over, _) = sheet.strain();
    // Where on the cut it tore (z), lowest and highest.
    let torn_z = torn_at
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &z| {
            (lo.min(z), hi.max(z))
        });
    let drop = p
        .iter()
        .zip(cut)
        .map(|(q, c)| c[2] - q[2])
        .fold(0.0, f64::max);
    tracing::info!(
        target: thinfer_core::trace::DIAG,
        particles = p.len(),
        edges = edges.len(),
        stretch = format!("{stretch:.2}"),
        torn,
        torn_z = format!("{:.3}..{:.3}", torn_z.0, torn_z.1),
        over_mm = format!("{:.1}", over * 1e3),
        drop_mm = format!("{:.0}", drop * 1e3),
        substeps = sub_n,
        "cloth drape"
    );
    positions.copy_from_slice(&sheet.vertices());
}

/// One frame of a clip, as the cloth sees it: the posed body (its skin's
/// points and outward normals, over the body's triangles) and where the
/// skinning puts each cloth vertex (held vertices are pinned there).
pub struct Posed {
    pub body: Vec<V3>,
    pub normals: Vec<V3>,
    pub cloth: Vec<V3>,
    /// The other garments' points (each over [`Layered`]'s triangles).
    pub others: Vec<Vec<V3>>,
}

/// The other garments a cloth moves among: each one's triangles and rest
/// points (the side of it the cloth lies on at rest is the side it keeps),
/// and the gap it keeps from them.
pub struct Layered<'a> {
    pub others: Vec<(&'a [[u32; 3]], &'a [V3])>,
    pub gap: f64,
}

/// The cloth (`positions` as it hangs at rest, `tris`) simulated through
/// a clip of `frames` frames at `fps`: the vertices `free` marks move as
/// cloth, the rest are pinned where `posed` (per frame) skins them. Kept
/// `clear` off the posed body (`body_tris`), above the floor (`floor`
/// along `up`), in air `air` (per frame; it also drags on the cloth's own
/// motion), among the other garments `layered`. `slack`: the cloth hangs looser than it is long (its edges
/// resist only stretching). Each frame's vertex positions (posed space).
#[allow(clippy::too_many_arguments)]
pub fn animate(
    positions: &[V3],
    tris: &[[u32; 3]],
    free: &[bool],
    slack: bool,
    areal: f64,
    bend: f64,
    clear: f64,
    up: V3,
    floor: f64,
    fps: f32,
    air: &[V3],
    body_tris: &[[u32; 3]],
    layered: &Layered<'_>,
    frames: usize,
    posed: &mut dyn FnMut(usize) -> Posed,
) -> Vec<Vec<V3>> {
    let mut sheet = Sheet::new(
        positions,
        slack.then_some(positions),
        tris,
        free,
        areal,
        bend,
    );
    // Each particle's first vertex (its pinned place is that vertex's).
    let mut first = vec![usize::MAX; sheet.p.len()];
    for (v, &i) in sheet.particle.iter().enumerate() {
        if first[i] == usize::MAX {
            first[i] = v;
        }
    }
    // The side of each other garment each particle lies on at rest.
    let sides: Vec<Vec<bool>> = layered
        .others
        .iter()
        .map(|(t, rest)| {
            let n = super::vertex_normals(rest, t);
            let surface = Collider::new(rest, &n, t);
            sheet
                .cut
                .iter()
                .map(|&q| surface.outside(q).0 >= 0.0)
                .collect()
        })
        .collect();
    let frame_dt = 1.0 / fps.max(1.0) as f64;
    // Steps per frame: no longer than the still drape's.
    let per_frame = (frame_dt / DT).ceil().max(1.0) as usize;
    let mut out = Vec::with_capacity(frames);
    let mut prev: Vec<V3> = Vec::new();
    // The body as the last substep left it (its points and normals).
    let (mut body_at, mut normals_at): (Vec<V3>, Vec<V3>) = (Vec::new(), Vec::new());
    let (mut over, mut torn) = (0.0f64, 0usize);
    let (mut worst_frame, mut torn_where) = (0usize, (0usize, f64::INFINITY, f64::NEG_INFINITY));
    for f in 0..frames {
        let pose = posed(f);
        let target: Vec<V3> = first.iter().map(|&v| pose.cloth[v]).collect();
        let a = air.get(f).copied().unwrap_or([0.0; 3]);
        let sub_n = per_frame * sheet.substeps(a, clear, frame_dt / per_frame as f64);
        let dt = frame_dt / sub_n as f64;
        // The other garments, as the frame poses them.
        let other_n: Vec<Vec<V3>> = pose
            .others
            .iter()
            .zip(&layered.others)
            .map(|(p, (t, _))| super::vertex_normals(p, t))
            .collect();
        let shells: Vec<Shell<'_>> = pose
            .others
            .iter()
            .zip(&other_n)
            .zip(&layered.others)
            .zip(&sides)
            .map(|(((p, n), (t, _)), side)| Shell {
                surface: Collider::new(p, n, t),
                outside: side,
            })
            .collect();
        if f == 0 {
            let body = Collider::new(&pose.body, &pose.normals, body_tris);
            let settle = Surround {
                body: &body,
                clear,
                up,
                floor,
                air: a,
                keep: KEEP.powf(dt / DT),
                drag: true,
                moved_from: None,
                shells: &shells,
                gap: layered.gap,
            };
            sheet.p.clone_from(&target);
            for step in 0..(SETTLE / dt).ceil() as usize {
                sheet.step(&settle, dt, step % sub_n == 0);
            }
            sheet.v.iter_mut().for_each(|v| *v = [0.0; 3]);
        } else {
            // The body moves through the frame (a leg swings several
            // centimeters a frame: posed only at the frame's end, it jumped
            // past the cloth, which was pushed out the wrong side).
            let (from, from_n) = (body_at.clone(), normals_at.clone());
            for step in 0..sub_n {
                let t = (step + 1) as f64 / sub_n as f64;
                let lerp = |a: &[V3], b: &[V3]| -> Vec<V3> {
                    a.iter()
                        .zip(b)
                        .map(|(x, y)| add(*x, scale(sub(*y, *x), t)))
                        .collect()
                };
                let last = std::mem::take(&mut body_at);
                body_at = lerp(&from, &pose.body);
                normals_at = lerp(&from_n, &pose.normals)
                    .into_iter()
                    .map(|n| scale(n, 1.0 / norm(n).max(1e-12)))
                    .collect();
                let body = Collider::new(&body_at, &normals_at, body_tris);
                let around = Surround {
                    body: &body,
                    clear,
                    up,
                    floor,
                    air: a,
                    keep: 1.0,
                    drag: true,
                    moved_from: Some(&last),
                    shells: &shells,
                    gap: layered.gap,
                };
                for (i, q) in sheet.p.iter_mut().enumerate() {
                    if sheet.fixed[i] {
                        *q = add(prev[i], scale(sub(target[i], prev[i]), t));
                    }
                }
                sheet.step(&around, dt, step == 0);
            }
        }
        body_at.clone_from(&pose.body);
        normals_at.clone_from(&pose.normals);
        let (o, t) = sheet.strain();
        over = over.max(o);
        if t > torn {
            torn = t;
            worst_frame = f;
            torn_where = sheet.torn_where();
        }
        prev = target;
        out.push(sheet.vertices());
    }
    tracing::info!(
        target: thinfer_core::trace::DIAG,
        particles = sheet.p.len(),
        free = sheet.fixed.iter().filter(|f| !**f).count(),
        frames,
        most_torn = torn,
        worst_frame,
        torn_by_held = torn_where.0,
        torn_cut_z = format!("{:.3}..{:.3}", torn_where.1, torn_where.2),
        over_mm = format!("{:.1}", over * 1e3),
        "cloth through a clip"
    );
    out
}

/// Morph targets for per-frame offsets: `rows[f]` (one flat row per frame,
/// every clip's frames in turn, `group` values per vertex) is about
/// `sum_k weights[f][k] targets[k]`. Principal components of the frames
/// (through their Gram matrix: there are far fewer frames than values per
/// frame), strongest first, until no vertex's group lies further than
/// `tolerance` from its frame in any frame, or `most` targets.
/// Returns the targets and each frame's weights.
pub fn principal_targets(
    rows: &[Vec<f32>],
    group: usize,
    tolerance: f64,
    most: usize,
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let n = rows.len();
    let mut g = vec![0.0f64; n * n];
    for a in 0..n {
        for b in a..n {
            let d: f64 = rows[a]
                .iter()
                .zip(&rows[b])
                .map(|(&x, &y)| x as f64 * y as f64)
                .sum();
            g[a * n + b] = d;
            g[b * n + a] = d;
        }
    }
    let (lam, u) = super::correctives::sym_eigen(&g, n);
    let width = rows.first().map_or(0, Vec::len);
    let mut left: Vec<Vec<f32>> = rows.to_vec();
    let worst = |left: &[Vec<f32>]| -> f64 {
        left.iter()
            .flat_map(|r| {
                r.chunks(group)
                    .map(|c| c.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt())
            })
            .fold(0.0, f64::max)
    };
    let mut targets: Vec<Vec<f32>> = Vec::new();
    let mut weights = vec![Vec::new(); n];
    for (k, &l) in lam.iter().enumerate() {
        if targets.len() >= most || l <= 0.0 || worst(&left) <= tolerance {
            break;
        }
        let sigma = l.sqrt();
        let mut t = vec![0.0f64; width];
        for (f, row) in rows.iter().enumerate() {
            let c = u[f * n + k] / sigma;
            if c == 0.0 {
                continue;
            }
            for (x, &y) in t.iter_mut().zip(row) {
                *x += c * y as f64;
            }
        }
        let t: Vec<f32> = t.into_iter().map(|x| x as f32).collect();
        for (f, (w, r)) in weights.iter_mut().zip(&mut left).enumerate() {
            let c = (sigma * u[f * n + k]) as f32;
            w.push(c);
            for (x, &y) in r.iter_mut().zip(&t) {
                *x -= c * y;
            }
        }
        targets.push(t);
    }
    (targets, weights)
}

/// A hinge: two triangles across an edge, its four particles (the edge's
/// two, then each triangle's third) and their cotangent weights `K`
/// (Bergou, Wardetzky, Harmon, Zorin, Grinspun 2006, "A quadratic bending
/// model for inextensible surfaces"): `sum K_j x_j` is the hinge's
/// curvature (zero where the cloth lies flat), its energy
/// `3 B / (A0 + A1) |sum K_j x_j|^2 / 2` for bending rigidity `B`.
struct Hinge {
    at: [usize; 4],
    k: [f64; 4],
    /// `(A0 + A1) / (3 B)`: the XPBD compliance of the constraint
    /// `sum K_j x_j = 0`.
    compliance: f64,
}

fn cot(a: V3, b: V3) -> Option<f64> {
    let s = norm(crate::anny::geom::cross(a, b));
    (s > 1e-14).then(|| dot(a, b) / s)
}

/// The hinges of `tris` at the points `x` (the cloth as cut: its weights
/// are the cut's), for bending rigidity `bend` (N m).
fn hinges(x: &[V3], tris: &[[usize; 3]], bend: f64) -> Vec<Hinge> {
    let mut across: std::collections::HashMap<(usize, usize), Vec<usize>> = Default::default();
    for t in tris {
        for k in 0..3 {
            let (a, b, c) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
            across.entry((a.min(b), a.max(b))).or_default().push(c);
        }
    }
    let area = |a: V3, b: V3, c: V3| 0.5 * norm(crate::anny::geom::cross(sub(b, a), sub(c, a)));
    // In a fixed order: the solve is Gauss-Seidel, its result depends on
    // the order (a map's order changed every bake).
    let mut across: Vec<_> = across.into_iter().collect();
    across.sort_unstable_by_key(|&(e, _)| e);
    across
        .into_iter()
        .filter_map(|((i0, i1), opp)| {
            let [i2, i3] = opp[..] else { return None };
            let (x0, x1, x2, x3) = (x[i0], x[i1], x[i2], x[i3]);
            let e0 = sub(x1, x0);
            let c01 = cot(e0, sub(x2, x0))?;
            let c02 = cot(e0, sub(x3, x0))?;
            let c03 = cot(scale(e0, -1.0), sub(x2, x1))?;
            let c04 = cot(scale(e0, -1.0), sub(x3, x1))?;
            let a = area(x0, x1, x2) + area(x0, x1, x3);
            Some(Hinge {
                at: [i0, i1, i2, i3],
                k: [c03 + c04, c01 + c02, -c01 - c03, -c02 - c04],
                compliance: a / (3.0 * bend),
            })
        })
        .collect()
}

/// Each particle's area-weighted normal (unnormalized).
fn particle_normals(p: &[V3], tris: &[[usize; 3]]) -> Vec<V3> {
    let mut normal = vec![[0.0; 3]; p.len()];
    for t in tris {
        let n = crate::anny::geom::cross(sub(p[t[1]], p[t[0]]), sub(p[t[2]], p[t[0]]));
        for &i in t {
            normal[i] = add(normal[i], n);
        }
    }
    normal
}

/// Vertices nearer than this (m) are one place: a garment's seams (where
/// its pieces or its texture's islands meet) carry each place twice, cut
/// from either side and so a rounding apart. Welded exactly, a seam was
/// left open and the cloth tore along it.
const WELD: f64 = 1e-5;

/// One particle per place: each vertex's particle, and the particles.
fn weld(positions: &[V3]) -> (Vec<usize>, Vec<V3>) {
    let cell = |q: &V3| q.map(|x| (x / WELD).floor() as i64);
    let mut grid: std::collections::HashMap<[i64; 3], Vec<usize>> = Default::default();
    let mut particle = Vec::with_capacity(positions.len());
    let mut p: Vec<V3> = Vec::new();
    for q in positions {
        let c = cell(q);
        let mut found = None;
        'look: for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(&i) = grid
                        .get(&[c[0] + dx, c[1] + dy, c[2] + dz])
                        .and_then(|list| list.iter().find(|&&i| norm(sub(p[i], *q)) <= WELD))
                    {
                        found = Some(i);
                        break 'look;
                    }
                }
            }
        }
        let i = found.unwrap_or_else(|| {
            p.push(*q);
            grid.entry(c).or_default().push(p.len() - 1);
            p.len() - 1
        });
        particle.push(i);
    }
    (particle, p)
}

/// Rounds of [`tauten`].
const TAUT_ROUNDS: usize = 60;

/// Pull the layer's points that `free` marks taut over the body, as cloth
/// in tension spans a hollow instead of following the skin into it (a strap
/// over the hollow above the collarbone, a bodice across the breastbone):
/// each round every free point moves to its neighbours' middle, but only
/// outward (along the layer's own normal there) and never into the body
/// (`clear` off it). Moved only out, the piece keeps its width and its
/// edges; where the skin is convex it stays on it.
pub fn tauten(
    positions: &mut [V3],
    tris: &[[u32; 3]],
    free: &[bool],
    body: &Collider<'_>,
    clear: f64,
) {
    let (particle, mut p) = weld(positions);
    let mut moves = vec![true; p.len()];
    for (&i, &f) in particle.iter().zip(free) {
        moves[i] &= f;
    }
    let mut near: Vec<Vec<usize>> = vec![Vec::new(); p.len()];
    for t in tris {
        for k in 0..3 {
            let (a, b) = (particle[t[k] as usize], particle[t[(k + 1) % 3] as usize]);
            if a != b && !near[a].contains(&b) {
                near[a].push(b);
                near[b].push(a);
            }
        }
    }
    // The layer's outward normals (area-weighted, welded).
    let mut normal = vec![[0.0; 3]; p.len()];
    for t in tris {
        let [a, b, c] = t.map(|v| particle[v as usize]);
        let n = crate::anny::geom::cross(sub(p[b], p[a]), sub(p[c], p[a]));
        for i in [a, b, c] {
            normal[i] = add(normal[i], n);
        }
    }
    for _ in 0..TAUT_ROUNDS {
        let before = p.clone();
        for i in 0..p.len() {
            if !moves[i] || near[i].is_empty() {
                continue;
            }
            let mid = scale(
                near[i].iter().fold([0.0; 3], |s, &j| add(s, before[j])),
                1.0 / near[i].len() as f64,
            );
            let n = scale(normal[i], 1.0 / norm(normal[i]).max(1e-12));
            let out = dot(sub(mid, before[i]), n).max(0.0);
            let mut q = add(before[i], scale(n, out));
            let (o, bn) = body.outside(q);
            if o < clear {
                q = add(q, scale(bn, clear - o));
            }
            p[i] = q;
        }
    }
    for (q, &i) in positions.iter_mut().zip(&particle) {
        *q = p[i];
    }
}
