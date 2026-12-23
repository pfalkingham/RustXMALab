//! Low-pass filtering of a rigid body's poses: the rotation as a unit quaternion, the
//! position as the path of the body's centre.
//!
//! Not a port: the default mode's pose filter (ledger A234), in place of XMALab 3's, which
//! filters the six stored numbers of a pose one by one (ledger A9). Those are the wrong
//! numbers to average, for two reasons:
//!
//! - Near a full turn from the reference orientation the axis of the rotation vector is
//!   whatever the noise says. Its components then jump between frames, and a filter that
//!   averages across the jumps gives a rotation up to 180 degrees wrong. No choice of the
//!   number of turns mends that ([`crate::rigid::make_rotations_nearest`], ledger A229). A
//!   unit quaternion has no such place: rotations that are close together have quaternions
//!   that are close together, once each has the sign that is nearer to the one before.
//! - The stored translation is `t = c - R w` for a point `c` of the body at `w` in the world.
//!   It swings with the rotation, on a lever as long as the distance from the world's origin.
//!   Filtered apart from the rotation it no longer belongs to it, and the body is put in the
//!   wrong place. The path of a point in the middle of the body has no such lever.
//!
//! The result does not depend on how the reference is placed or turned, only on the movement
//! and on which point of the body is the centre.
//!
//! # When there is no average to take
//!
//! The filtered quaternion is a weighted average of those around the frame, and its length
//! says how well they agree: 1 for one rotation throughout, less the further they are spread.
//! Below 0.9 ([`MIN_AGREEMENT`]) the average does not stand for the frame, and the frame keeps
//! its unfiltered pose. There are two ways to get there:
//!
//! - **The body turns too fast for the cutoff.** The quaternion of a body that turns steadily
//!   at `n` turns a second goes round `n / 2` times a second, and the filter takes from its
//!   length what it takes from any movement of that frequency. At `rate` frames a second and
//!   with the cutoff corrected for the two passes, what is left is
//!   `1 / (1 + (sqrt(2) - 1) (tan(pi n / (2 rate)) / tan(pi cutoff / rate))^8)`. That is 0.9
//!   at `n = (2 rate / pi) atan(0.848 tan(pi cutoff / rate))`, about 1.7 turns a second for
//!   every Hz of the cutoff (a little more where the cutoff is a large part of the frame
//!   rate). With a cutoff of 10 Hz that is 17 turns a second, 24 degrees a frame at 250
//!   frames a second. In a faster turn the frames keep their poses, but for some near the ends
//!   of the run and where such a turn reverses: there the average can be long and still be far
//!   from the frame, by over 100 degrees in the worst cases measured.
//! - **Some of the poses are wrong**, a body flipped over for a few frames. The frames around
//!   them may keep their poses, and so may a flipped one: the filter does not mend it.
//!
//! Where filtered frames meet unfiltered ones the result can jump.
//!
//! The ends of a run are filtered less well than its middle, the more so the faster the body
//! turns and the lower the cutoff: the filter continues the run by only a few frames
//! ([`crate::filter`]). That is so with either way of filtering.

use nalgebra::Vector4;

use crate::camera::{RigidTransform, rodrigues_to_matrix};
use crate::filter::{ButterworthLowPass, MIN_FILTERED_RUN};
use crate::rigid::{NO_LENGTH, body_to_world, nearest_turns};
use crate::{Point3, Vector3};

/// The least length of a filtered quaternion that is used: how well the rotations it averages
/// agree. For rotations spread by a root mean square angle `a` about their average it is
/// about `1 - a^2 / 8`, so 0.9 stands for a spread of about 50 degrees. Noise and ordinary
/// movements stay close to 1.
pub const MIN_AGREEMENT: f64 = 0.9;

/// The longest unfiltered rotation vector whose number of turns is followed. The digits a
/// longer one spends on its turns are missing from the angle.
const LONGEST: f64 = 1e7;

/// Low-pass filters one run of consecutive poses of a rigid body. One pose comes back for
/// every pose given, in order.
///
/// The poses are world to body, `x_body = R x_world + t`; `centre` is the middle of the body
/// in body coordinates. A run of [`MIN_FILTERED_RUN`] frames or fewer, or one the filter
/// refuses ([`crate::filter::filter_run`]), comes back as it is, to the bit (ledger A8, A209).
/// Otherwise, with `filter` run forwards and backwards over every series:
///
/// 1. each rotation vector becomes a unit quaternion, with the sign that is nearer to the one
///    before it; the four components are filtered and the result is made a unit quaternion
///    again;
/// 2. that becomes a rotation vector, written with the whole number of turns nearest to the
///    unfiltered vector of the same frame, so that the two can be compared and plotted
///    together;
/// 3. the position of `centre` in the world is filtered, and the translation is the one that
///    puts the centre there with the filtered rotation.
///
/// A frame whose filtered quaternion is shorter than [`MIN_AGREEMENT`] before it is made a
/// unit quaternion keeps its unfiltered pose, rotation and translation. That is so in a turn
/// faster than about 1.7 turns a second for every Hz of the cutoff, and can be so beside poses
/// that are far off, and for those poses themselves: see the module's documentation. Whatever
/// the cutoff, the body must also turn less than 180 degrees between one frame and the next:
/// of two rotations further apart than that, the shorter way round is taken.
///
/// Not a port; the module's documentation says why it is not done as XMALab 3 does it.
///
/// Any argument is accepted:
///
/// - A frame whose filtered quaternion or position is not finite keeps its unfiltered pose.
/// - The filter carries a value that is not finite to every frame of the run. So one pose with
///   such a value, or with a rotation vector too long for its length to be computed (1e300),
///   leaves the whole run unfiltered.
/// - A rotation vector longer than 1e7 is filtered like any other, but the filtered vector is
///   then written without its turns, from 0 to 360 degrees: the turns would cost the angle its
///   digits.
/// - A `centre` that is not finite is taken as the origin. One far from the body costs digits
///   of the translation, about 1e-16 of its distance.
#[must_use]
pub fn filter_poses(
    filter: &ButterworthLowPass,
    poses: &[RigidTransform],
    centre: Point3,
) -> Vec<RigidTransform> {
    if poses.len() <= MIN_FILTERED_RUN {
        return poses.to_vec();
    }
    let centre = if centre.coords.iter().all(|v| v.is_finite()) {
        centre
    } else {
        Point3::origin()
    };
    let mut quaternions: Vec<Vector4<f64>> = Vec::with_capacity(poses.len());
    for p in poses {
        let q = quaternion(&p.rotation);
        // Noise picks the sign after a pose flipped by about 180 degrees. If it is the wrong
        // one, the average around the flip is short and those frames keep their poses.
        let opposite = quaternions.last().is_some_and(|before| q.dot(before) < 0.0);
        quaternions.push(if opposite { -q } else { q });
    }
    let path: Vec<Vector3> = poses
        .iter()
        .map(|p| body_to_world(p, centre).coords)
        .collect();
    let (Some(quaternions), Some(path)) = (
        filter_components(filter, &quaternions),
        filter_components(filter, &path),
    ) else {
        return poses.to_vec();
    };
    poses
        .iter()
        .zip(quaternions.iter().zip(&path))
        .map(|(raw, (q, w))| filtered_pose(raw, q, w, centre).unwrap_or(*raw))
        .collect()
}

/// The pose with the rotation of the filtered quaternion `q` and `centre` at `w` in the world.
/// `None` when there is no such pose, or `q` is too short to stand for the frame.
fn filtered_pose(
    raw: &RigidTransform,
    q: &Vector4<f64>,
    w: &Vector3,
    centre: Point3,
) -> Option<RigidTransform> {
    let length = q.norm();
    if !(length.is_finite() && length >= MIN_AGREEMENT) {
        return None;
    }
    let mut rotation = rotation_vector(&(q / length));
    if raw.rotation.norm() <= LONGEST {
        rotation = nearest_turns(rotation, &raw.rotation);
    }
    let translation = centre.coords - rodrigues_to_matrix(&rotation) * w;
    let finite = |v: &Vector3| v.iter().all(|x| x.is_finite());
    (finite(&rotation) && finite(&translation)).then_some(RigidTransform {
        rotation,
        translation,
    })
}

/// Each component of a series of vectors through the filter. `None` when the filter refuses.
fn filter_components<const N: usize>(
    filter: &ButterworthLowPass,
    series: &[nalgebra::SVector<f64, N>],
) -> Option<Vec<nalgebra::SVector<f64, N>>> {
    let mut out = vec![nalgebra::SVector::<f64, N>::zeros(); series.len()];
    for k in 0..N {
        let component: Vec<f64> = series.iter().map(|v| v[k]).collect();
        for (o, x) in out.iter_mut().zip(filter.filter(&component)?) {
            o[k] = x;
        }
    }
    Some(out)
}

/// The unit quaternion (scalar first) of a rotation vector of any length.
fn quaternion(r: &Vector3) -> Vector4<f64> {
    let angle = r.norm();
    let half = 0.5 * angle;
    let s = if angle > NO_LENGTH {
        half.sin() / angle
    } else {
        0.5
    };
    Vector4::new(half.cos(), s * r.x, s * r.y, s * r.z)
}

/// The rotation vector of a unit quaternion (scalar first), 0 to 2 pi long.
fn rotation_vector(q: &Vector4<f64>) -> Vector3 {
    let v = Vector3::new(q[1], q[2], q[3]);
    let length = v.norm();
    if length > NO_LENGTH {
        v * (2.0 * length.atan2(q[0]) / length)
    } else {
        Vector3::zeros()
    }
}
