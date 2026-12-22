/*! Faithful port of LAPACK's `lasv2` subroutine with Rust generic types.

Given the elements `f`, `g`, and `h` of an upper-triangular matrix:
```text
[ f  g ]
[ 0  h ]
```
[`lasv2`] computes the singular values and vectors of that matrix. As in LAPACK,
singular values are not guaranteed to be positive, although we do guarantee that
`σ_max.abs() >= σ_min.abs()`.

This function operates on `T: num_traits::Float`, which is automatically implemented
for `f32` and `f64` and can be implemented for custom types as desired. While the code
guarantees accuracy up to a few units in last place for `f32` and `f64`, no guarantees
are made for alternative types that do not share behavior with IEEE floats.

*/
use num_traits::Float;

/** Computes the singular value decomposition of a 2-by-2 triangular matrix.

This method implements the same function signature as LAPACK.
*/
#[expect(clippy::too_many_arguments, reason = "matches LAPACK signature")]
#[inline]
pub fn lasv2<T: Float>(
    f: &T,
    g: &T,
    h: &T,
    ssmin: &mut T,
    ssmax: &mut T,
    snr: &mut T,
    csr: &mut T,
    snl: &mut T,
    csl: &mut T,
) {
    let two = T::one() + T::one();
    let four = two + two;

    // Order the diagonal entries by magnitude.
    let swap = h.abs() > f.abs();
    let (ft, ht) = if swap { (*h, *f) } else { (*f, *h) };
    let (fa, ha) = (ft.abs(), ht.abs());
    let gt = *g;
    let ga = gt.abs();

    let (clt, srt, slt, crt, use_rotation_signs);
    // LAPACK uses half the spacing at one under round-to-nearest.
    let eps = T::epsilon() / two;
    // Compare 2^p times the larger diagonal magnitude with |g|.
    // Cap the operand to keep scaling exact even near overflow.
    let scaled = fa.min(T::max_value() * eps) * (T::one() / eps);
    if ga == T::zero() {
        // Diagonal matrix
        use_rotation_signs = fa.is_nan() || ha.is_nan();
        *ssmin = ha;
        *ssmax = fa;
        (clt, crt) = (T::one(), T::one());
        (slt, srt) = (T::zero(), T::zero());
    } else if ga > scaled && fa.is_finite() {
        // Both snr and csl are 1, so the leading value has the sign of g.
        *ssmax = gt;
        let small = if ha > T::one() {
            fa / (ga / ha)
        } else {
            (fa / ga) * ha
        };
        *ssmin = small.copysign(gt.signum() * f.signum() * h.signum());

        // Using the original diagonals here undoes the swap directly.
        (*csl, *snr) = (T::one(), T::one());
        *snl = *h / gt;
        *csr = *f / gt;
        return;
    } else {
        // Normal case
        let d = fa - ha;
        let mut l = if d == fa {
            T::one() // Handle infinite F or H
        } else {
            d / fa
        }; // Note that 0.0 <= l <= 1.0
        let m = gt / ft; // Note that abs(m) <= 1/ε
        let mm = m.powi(2);

        let mut t = two - l; // T >= 1.0

        let s = (mm + t.powi(2)).sqrt(); // 1 <= s <= 1 + 1/ε
        let r = if l == T::zero() {
            m.abs()
        } else {
            (mm + l.powi(2)).sqrt()
        }; // 0 <= r <= 1 + 1/ε

        let a = (s + r) / two; // 1 <= a <= 1 + abs(m);

        use_rotation_signs = a.is_nan();
        *ssmin = ha / a;
        *ssmax = fa * a;

        t = match (mm == T::zero(), l == T::zero()) {
            // Even a tiny nonzero g sets the rotation when fa == ha.
            (true, true) => two.copysign(ft) * gt.signum(),
            (true, false) => gt / d.copysign(ft) + m / t,
            (false, _) => (m / (s + t) + m / (r + l)) * (T::one() + a),
        };
        l = (t.powi(2) + four).sqrt();
        crt = two / l;
        srt = t / l;
        clt = (crt + srt * m) / a;
        slt = (ht / ft) * srt / a;
    }

    if swap {
        (*csl, *csr) = (srt, slt);
        (*snl, *snr) = (crt, clt);
    } else {
        (*csl, *csr) = (clt, crt);
        (*snl, *snr) = (slt, srt);
    }

    if use_rotation_signs {
        // Keep the rotation-based sign rule for NaNs.
        let (rotation, entry) = if ga > fa { (srt, gt) } else { (crt, ft) };
        let tsign = rotation.signum() * clt.signum() * entry.signum();
        *ssmax = ssmax.copysign(tsign);
        *ssmin = ssmin.copysign(tsign * f.signum() * h.signum());
    } else {
        // In the normal case crt and clt are positive. When ga > fa,
        // srt has the sign of gt / ft, so srt * gt has the sign of ft.
        // The second sign then follows from the determinant, including signed zeros.
        *ssmax = ssmax.copysign(ft);
        *ssmin = ssmin.copysign(ht);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_ulps_eq;
    use rstest::rstest;

    const SMALL_F64: f64 = 1e-15;
    const LARGE_F64: f64 = 1e30;

    #[rstest]
    #[case::single(f32::EPSILON / 2.0)]
    #[case::double(f64::EPSILON / 2.0)]
    fn test_large_g_threshold<T: Float + std::fmt::Debug>(#[case] cutoff: T) {
        let two = T::one() + T::one();
        let g = -T::one();
        let step = cutoff * T::epsilon();
        for (x, large_g) in [
            (cutoff - step, true),
            (cutoff, false),
            (cutoff + step, false),
        ] {
            for (f, h) in [(x, x / two), (x / two, x)] {
                let [mut lo, mut hi, mut sr, mut cr, mut sl, mut cl] = [T::zero(); 6];
                lasv2(
                    &f, &g, &h, &mut lo, &mut hi, &mut sr, &mut cr, &mut sl, &mut cl,
                );

                // Negative g distinguishes the branches by the signs of both values.
                assert_eq!(hi.is_sign_negative(), large_g);
                assert_eq!(lo.is_sign_negative(), large_g);
                if large_g {
                    assert_eq!(hi, g);
                    assert_eq!((sr, cr, sl, cl), (T::one(), f / g, h / g, T::one()));
                }
            }
        }
    }

    #[rstest]
    #[case::eye((1.0, 0.0, 1.0))]
    #[case::eye_neg((-1.0, 0.0, -1.0))]
    #[case::topright((0.0, 5.0, 0.0))]
    #[case::diagonal((3.0, 0.0, 4.0))]
    #[case::standard((-2.0, 5.0, -3.0))]
    #[case::zero((0.0, 0.0, 0.0))]
    #[case::degenerate((LARGE_F64, 1e8, SMALL_F64))]
    #[case::nilpotent_g((0.0, 5.0, 0.0))]
    #[case::nilpotent_f((5.0, 0.0, 0.0))]
    #[case::nilpotent_h((0.0, 0.0, 5.0))]
    #[case::all_tiny_positive((SMALL_F64, SMALL_F64, SMALL_F64))]
    #[case::all_tiny_negative((-SMALL_F64, -SMALL_F64, -SMALL_F64))]
    #[case::large_mixed_signs((LARGE_F64, -LARGE_F64, LARGE_F64))]
    #[case::large_opposite_signs((-LARGE_F64, LARGE_F64, -LARGE_F64))]
    fn test_lasv2_param(#[case] (f, g, h): (f64, f64, f64)) {
        let (mut ssmin, mut ssmax, mut snr, mut csr, mut snl, mut csl) =
            (0.0_f64, 0.0, 0.0, 0.0, 0.0, 0.0);

        lasv2(
            &f, &g, &h, &mut ssmin, &mut ssmax, &mut snr, &mut csr, &mut snl, &mut csl,
        );
        assert!(ssmax.abs() >= ssmin);
        assert!((ssmin <= 0.0 && ssmax <= 0.0) || ssmin >= 0.0);
        assert_ulps_eq!(snr * snr + csr * csr, 1.0, max_ulps = 4);
        assert_ulps_eq!(snl * snl + csl * csl, 1.0, max_ulps = 4);

        // Validate rotation matrices approximately
        let matrix = faer::mat![[f, g], [0.0, h]];

        // Compare against faer SVD
        let svd = matrix.svd().unwrap();
        assert_ulps_eq!(ssmin.abs(), svd.S()[1], max_ulps = 10);
        assert_ulps_eq!(ssmax.abs(), svd.S()[0], max_ulps = 10);

        let u = faer::mat![[csl, -snl], [snl, csl]];
        let v = faer::mat![[csr, -snr], [snr, csr]];

        let reconstructed = u * faer::mat![[ssmax, 0.0], [0.0, ssmin]] * v.transpose();
        assert_ulps_eq!(reconstructed[(0, 0)], f, max_ulps = 10);
        assert_ulps_eq!(reconstructed[(0, 1)], g, max_ulps = 10);
        let max_in = f64::max(f, f64::max(g, h));
        let min_in = f64::min(f, f64::min(g, h));
        assert_ulps_eq!(
            reconstructed[(1, 0)].abs(),
            0.0,
            epsilon = f64::max((max_in - min_in).abs(), 1.0) * f64::EPSILON * 4.0
        );
        assert_ulps_eq!(reconstructed[(1, 1)], h, max_ulps = 10);
    }
}
