//! Named camera views of a character: the head as portrait photos frame it
//! (front, turned), the whole body, and close-ups.

use glam::{Quat, Vec3};

use crate::{Camera, Character};

/// The head views' camera distance (m): the photos' (the dense face fit's
/// error falls to ~3 m and no further: a portrait lens). At 1.05 m the face
/// stood out against the skull, which read 11% narrow and its crown high.
pub const PHOTO_DIST: f32 = 3.0;

/// Camera for a named view: face (front portrait), l45/r45/l20/r20/l90/back
/// (turned), portrait, body/bodyback/bodyside, bust/hips (+side/back),
/// mouth, chest, eyes, eyeside, top.
/// `pitch` (deg, + above) matches a photo's camera elevation.
pub fn camera(view: &str, ch: &Character, aspect: f32, pitch: f32) -> Camera {
    let (lo, hi) = ch.bounds;
    let fwd = if ch.eyes.is_empty() {
        Vec3::Z
    } else {
        let a: Vec3 = ch.eyes.iter().map(|e| e.axis).sum();
        Vec3::new(a.x, 0.0, a.z).normalize_or(Vec3::Z)
    };
    let eyes_mid = if ch.eyes.is_empty() {
        Vec3::new(0.5 * (lo.x + hi.x), hi.y - 0.12, 0.5 * (lo.z + hi.z))
    } else {
        ch.eyes.iter().map(|e| e.center).sum::<Vec3>() / ch.eyes.len() as f32
    };
    let fov = 16f32.to_radians();
    let (target, dist, yaw) = match view {
        "body" | "bodyback" | "bodyside" => {
            let c = 0.5 * (lo + hi);
            let hgt = (hi.y - lo.y) * 1.1;
            (
                c,
                hgt * 0.5 / (fov * 0.5).tan() / aspect.clamp(0.4, 1.0),
                match view {
                    "body" => 15f32,
                    "bodyside" => 90f32,
                    _ => 195f32,
                },
            )
        }
        "mouth" => (eyes_mid - Vec3::Y * 0.068, 0.42, 0.0),
        // Head to upper chest, as portrait photos frame it.
        "portrait" => (eyes_mid - Vec3::Y * 0.13, 1.75, 0.0),
        // Neck, collarbones and upper ribs.
        "chest" => (eyes_mid - Vec3::Y * 0.3, 1.2, 0.0),
        "eyes" => (eyes_mid, 0.36, 0.0),
        // Garment close-ups: the bust and the hips, front (turned a little,
        // as the body view is), side and back.
        "bust" | "bustside" | "bustback" | "hips" | "hipsside" | "hipsback" => {
            let down = if view.starts_with("bust") { 0.42 } else { 0.78 };
            let yaw = if view.ends_with("side") {
                90.0
            } else if view.ends_with("back") {
                195.0
            } else {
                15.0
            };
            (eyes_mid - Vec3::Y * down, 1.6, yaw)
        }
        // One eye in profile (lid thickness, the eyeball under the lids).
        "eyeside" => {
            let side = Quat::from_rotation_y(90f32.to_radians()) * fwd;
            (eyes_mid + side * 0.031, 0.16, 90.0)
        }
        // The crown from above and in front (parting, groom direction).
        "top" => {
            let target = eyes_mid + Vec3::Y * 0.08 - fwd * 0.06;
            let eye = target + (fwd * 0.35 + Vec3::Y * 0.9).normalize() * 0.9;
            return Camera {
                eye,
                target,
                up: fwd,
                fov_y: fov,
            };
        }
        v => {
            let yaw = match v {
                "l45" => 45.0,
                "r45" => -45.0,
                "l20" => 20.0,
                "l90" => 90.0,
                "back" => 180.0,
                "r20" => -20.0,
                _ => 0.0,
            };
            (eyes_mid - Vec3::Y * 0.035, PHOTO_DIST, yaw)
        }
    };
    // The head views as a portrait lens sees them: from the photos' distance,
    // framed as before (1.05 m at 16 deg).
    let fov = if dist == PHOTO_DIST {
        2.0 * ((fov * 0.5).tan() * 1.05 / PHOTO_DIST).atan()
    } else {
        fov
    };
    // A head view reaches up to the character's top (hair standing tall
    // was cut off by the face's framing), its bottom where it was, with a
    // margin of a twentieth of the frame above the top.
    let (target, fov) = if dist == PHOTO_DIST || view == "portrait" {
        let half = dist * (fov * 0.5).tan();
        let bottom = target.y - half;
        let top = (target.y + half).max(hi.y + 0.1 * half);
        let half = 0.5 * (top - bottom);
        (
            Vec3::new(target.x, bottom + half, target.z),
            2.0 * (half / dist).atan(),
        )
    } else {
        (target, fov)
    };
    let dir = Quat::from_rotation_y(yaw.to_radians()) * fwd;
    let dir = Quat::from_axis_angle(dir.cross(Vec3::Y).normalize(), pitch.to_radians()) * dir;
    Camera {
        eye: target + dir * dist,
        target,
        up: Vec3::Y,
        fov_y: fov,
    }
}
