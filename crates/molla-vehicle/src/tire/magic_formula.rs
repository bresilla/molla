//! Pacejka Magic Formula 6.1 steady-state tyre (Fx, Fy, Mz, My, combined slip).

use super::{TireCompliance, TireForces, TireModel, TireParams, TireSlip};
use molla_math::Real;
use std::f64::consts::PI;

const EPS: Real = 1.0e-6;

/// Magic Formula 6.1 coefficient set, named as in the TNO `.tir` property file.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MfCoefficients {
    pub longvl: Real,
    pub vxlow: Real,
    pub unloaded_radius: Real,
    pub width: Real,
    pub inflpres: Real,
    pub nompres: Real,
    pub fnomin: Real,
    pub vertical_stiffness: Real,
    pub longitudinal_stiffness: Real,
    pub lateral_stiffness: Real,
    pub pcfx1: Real,
    pub pcfx2: Real,
    pub pcfx3: Real,
    pub pcfy1: Real,
    pub pcfy2: Real,
    pub pcfy3: Real,
    pub presmin: Real,
    pub presmax: Real,
    pub fzmin: Real,
    pub fzmax: Real,
    pub kpumin: Real,
    pub kpumax: Real,
    pub alpmin: Real,
    pub alpmax: Real,
    pub cammin: Real,
    pub cammax: Real,
    pub lfzo: Real,
    pub lcx: Real,
    pub lmux: Real,
    pub lex: Real,
    pub lkx: Real,
    pub lhx: Real,
    pub lvx: Real,
    pub lcy: Real,
    pub lmuy: Real,
    pub ley: Real,
    pub lky: Real,
    pub lhy: Real,
    pub lvy: Real,
    pub ltr: Real,
    pub lres: Real,
    pub lxal: Real,
    pub lyka: Real,
    pub lvyka: Real,
    pub ls: Real,
    pub lkyc: Real,
    pub lkzc: Real,
    pub lmy: Real,
    pub pcx1: Real,
    pub pdx1: Real,
    pub pdx2: Real,
    pub pdx3: Real,
    pub pex1: Real,
    pub pex2: Real,
    pub pex3: Real,
    pub pex4: Real,
    pub pkx1: Real,
    pub pkx2: Real,
    pub pkx3: Real,
    pub phx1: Real,
    pub phx2: Real,
    pub pvx1: Real,
    pub pvx2: Real,
    pub ppx1: Real,
    pub ppx2: Real,
    pub ppx3: Real,
    pub ppx4: Real,
    pub rbx1: Real,
    pub rbx2: Real,
    pub rbx3: Real,
    pub rcx1: Real,
    pub rex1: Real,
    pub rex2: Real,
    pub rhx1: Real,
    pub qsy1: Real,
    pub qsy2: Real,
    pub qsy3: Real,
    pub qsy4: Real,
    pub qsy5: Real,
    pub qsy6: Real,
    pub qsy7: Real,
    pub qsy8: Real,
    pub pcy1: Real,
    pub pdy1: Real,
    pub pdy2: Real,
    pub pdy3: Real,
    pub pey1: Real,
    pub pey2: Real,
    pub pey3: Real,
    pub pey4: Real,
    pub pey5: Real,
    pub pky1: Real,
    pub pky2: Real,
    pub pky3: Real,
    pub pky4: Real,
    pub pky5: Real,
    pub pky6: Real,
    pub pky7: Real,
    pub phy1: Real,
    pub phy2: Real,
    pub pvy1: Real,
    pub pvy2: Real,
    pub pvy3: Real,
    pub pvy4: Real,
    pub ppy1: Real,
    pub ppy2: Real,
    pub ppy3: Real,
    pub ppy4: Real,
    pub ppy5: Real,
    pub rby1: Real,
    pub rby2: Real,
    pub rby3: Real,
    pub rby4: Real,
    pub rcy1: Real,
    pub rey1: Real,
    pub rey2: Real,
    pub rhy1: Real,
    pub rhy2: Real,
    pub rvy1: Real,
    pub rvy2: Real,
    pub rvy3: Real,
    pub rvy4: Real,
    pub rvy5: Real,
    pub rvy6: Real,
    pub qbz1: Real,
    pub qbz2: Real,
    pub qbz3: Real,
    pub qbz4: Real,
    pub qbz5: Real,
    pub qbz9: Real,
    pub qbz10: Real,
    pub qcz1: Real,
    pub qdz1: Real,
    pub qdz2: Real,
    pub qdz3: Real,
    pub qdz4: Real,
    pub qdz6: Real,
    pub qdz7: Real,
    pub qdz8: Real,
    pub qdz9: Real,
    pub qdz10: Real,
    pub qdz11: Real,
    pub qez1: Real,
    pub qez2: Real,
    pub qez3: Real,
    pub qez4: Real,
    pub qez5: Real,
    pub qhz1: Real,
    pub qhz2: Real,
    pub qhz3: Real,
    pub qhz4: Real,
    pub ppz1: Real,
    pub ppz2: Real,
    pub ssz1: Real,
    pub ssz2: Real,
    pub ssz3: Real,
    pub ssz4: Real,
}

impl MfCoefficients {
    /// Every scale factor 1, every shape coefficient 0, unbounded limits.
    pub const NEUTRAL: Self = Self {
        longvl: 16.7,
        vxlow: 1.0,
        unloaded_radius: 0.3,
        width: 0.2,
        inflpres: 2.0e5,
        nompres: 2.0e5,
        fnomin: 4000.0,
        vertical_stiffness: 2.0e5,
        longitudinal_stiffness: 4.0e5,
        lateral_stiffness: 1.0e5,
        pcfx1: 0.0,
        pcfx2: 0.0,
        pcfx3: 0.0,
        pcfy1: 0.0,
        pcfy2: 0.0,
        pcfy3: 0.0,
        presmin: 0.0,
        presmax: Real::INFINITY,
        fzmin: 0.0,
        fzmax: Real::INFINITY,
        kpumin: Real::NEG_INFINITY,
        kpumax: Real::INFINITY,
        alpmin: -PI / 2.0,
        alpmax: PI / 2.0,
        cammin: -PI / 2.0,
        cammax: PI / 2.0,
        lfzo: 1.0,
        lcx: 1.0,
        lmux: 1.0,
        lex: 1.0,
        lkx: 1.0,
        lhx: 1.0,
        lvx: 1.0,
        lcy: 1.0,
        lmuy: 1.0,
        ley: 1.0,
        lky: 1.0,
        lhy: 1.0,
        lvy: 1.0,
        ltr: 1.0,
        lres: 1.0,
        lxal: 1.0,
        lyka: 1.0,
        lvyka: 1.0,
        ls: 1.0,
        lkyc: 1.0,
        lkzc: 1.0,
        lmy: 1.0,
        pcx1: 0.0,
        pdx1: 0.0,
        pdx2: 0.0,
        pdx3: 0.0,
        pex1: 0.0,
        pex2: 0.0,
        pex3: 0.0,
        pex4: 0.0,
        pkx1: 0.0,
        pkx2: 0.0,
        pkx3: 0.0,
        phx1: 0.0,
        phx2: 0.0,
        pvx1: 0.0,
        pvx2: 0.0,
        ppx1: 0.0,
        ppx2: 0.0,
        ppx3: 0.0,
        ppx4: 0.0,
        rbx1: 0.0,
        rbx2: 0.0,
        rbx3: 0.0,
        rcx1: 0.0,
        rex1: 0.0,
        rex2: 0.0,
        rhx1: 0.0,
        qsy1: 0.0,
        qsy2: 0.0,
        qsy3: 0.0,
        qsy4: 0.0,
        qsy5: 0.0,
        qsy6: 0.0,
        qsy7: 0.0,
        qsy8: 0.0,
        pcy1: 0.0,
        pdy1: 0.0,
        pdy2: 0.0,
        pdy3: 0.0,
        pey1: 0.0,
        pey2: 0.0,
        pey3: 0.0,
        pey4: 0.0,
        pey5: 0.0,
        pky1: 0.0,
        pky2: 0.0,
        pky3: 0.0,
        pky4: 0.0,
        pky5: 0.0,
        pky6: 0.0,
        pky7: 0.0,
        phy1: 0.0,
        phy2: 0.0,
        pvy1: 0.0,
        pvy2: 0.0,
        pvy3: 0.0,
        pvy4: 0.0,
        ppy1: 0.0,
        ppy2: 0.0,
        ppy3: 0.0,
        ppy4: 0.0,
        ppy5: 0.0,
        rby1: 0.0,
        rby2: 0.0,
        rby3: 0.0,
        rby4: 0.0,
        rcy1: 0.0,
        rey1: 0.0,
        rey2: 0.0,
        rhy1: 0.0,
        rhy2: 0.0,
        rvy1: 0.0,
        rvy2: 0.0,
        rvy3: 0.0,
        rvy4: 0.0,
        rvy5: 0.0,
        rvy6: 0.0,
        qbz1: 0.0,
        qbz2: 0.0,
        qbz3: 0.0,
        qbz4: 0.0,
        qbz5: 0.0,
        qbz9: 0.0,
        qbz10: 0.0,
        qcz1: 0.0,
        qdz1: 0.0,
        qdz2: 0.0,
        qdz3: 0.0,
        qdz4: 0.0,
        qdz6: 0.0,
        qdz7: 0.0,
        qdz8: 0.0,
        qdz9: 0.0,
        qdz10: 0.0,
        qdz11: 0.0,
        qez1: 0.0,
        qez2: 0.0,
        qez3: 0.0,
        qez4: 0.0,
        qez5: 0.0,
        qhz1: 0.0,
        qhz2: 0.0,
        qhz3: 0.0,
        qhz4: 0.0,
        ppz1: 0.0,
        ppz2: 0.0,
        ssz1: 0.0,
        ssz2: 0.0,
        ssz3: 0.0,
        ssz4: 0.0,
    };

    /// 205/60R15 car tyre, the default parameter set of Pacejka's book (Fz0 = 4000 N).
    pub const fn car_205_60r15() -> Self {
        Self {
            longvl: 16.7,
            vxlow: 1.0,
            unloaded_radius: 0.3135,
            width: 0.205,
            inflpres: 2.2e5,
            nompres: 2.2e5,
            fnomin: 4000.0,
            vertical_stiffness: 2.0e5,
            longitudinal_stiffness: 4.0e5,
            lateral_stiffness: 1.0e5,
            pcfx3: 0.2,
            pcfy3: 0.5,
            presmin: 1.0e4,
            presmax: 1.0e6,
            fzmin: 100.0,
            fzmax: 10_000.0,
            kpumin: -1.5,
            kpumax: 1.5,
            alpmin: -1.5,
            alpmax: 1.5,
            cammin: -0.175,
            cammax: 0.175,
            pcx1: 1.6,
            pdx1: 1.0,
            pdx2: -0.1,
            pkx1: 16.0,
            rbx1: 8.3,
            rbx2: 5.0,
            rcx1: 0.9,
            qsy1: 0.01,
            qsy3: 0.0004,
            qsy4: 4.0e-5,
            qsy7: 0.85,
            qsy8: -0.4,
            pcy1: 1.3,
            pdy1: 1.0,
            pdy2: -0.05,
            pky1: -15.0,
            pky2: 2.0,
            pky4: 2.0,
            pky6: -1.0,
            rby1: 4.9,
            rby2: 2.2,
            rcy1: 1.0,
            rvy4: 20.0,
            rvy5: 2.0,
            rvy6: 10.0,
            qbz1: 10.0,
            qbz9: 10.0,
            qcz1: 1.1,
            qdz1: 0.12,
            qdz8: -0.05,
            ..Self::NEUTRAL
        }
    }

    /// 255/55R20 tyre, the TNO MF 6.1 example property file distributed with MFeval (Fz0 = 6752 N).
    pub const fn suv_255_55r20() -> Self {
        Self {
            longvl: 16.6,
            vxlow: 1.0,
            unloaded_radius: 0.393581,
            width: 0.255,
            inflpres: 2.6e5,
            nompres: 2.6e5,
            fnomin: 6752.0,
            vertical_stiffness: 322_913.0,
            longitudinal_stiffness: 407_611.8,
            lateral_stiffness: 235_336.8,
            pcfx1: 0.011418,
            pcfx2: -0.09366874,
            pcfx3: 0.2327015,
            pcfy1: -0.3458411,
            pcfy2: 0.1097591,
            pcfy3: 0.9352158,
            presmin: 2.0e5,
            presmax: 4.0e5,
            fzmin: 0.0,
            fzmax: 18_000.0,
            kpumin: -1.0,
            kpumax: 1.0,
            alpmin: -0.96,
            alpmax: 0.96,
            cammin: -0.105,
            cammax: 0.105,
            pcx1: 1.457908,
            pdx1: 1.173695,
            pdx2: -0.1092231,
            pdx3: -1.405534,
            pex1: 0.4041871,
            pex2: 0.09200699,
            pex3: 0.007666974,
            pex4: 0.3820414,
            pkx1: 50.35196,
            pkx2: -27.08501,
            pkx3: 0.8633528,
            phx1: -0.001620013,
            phx2: 0.001063534,
            pvx1: 0.07188903,
            pvx2: -0.008002583,
            ppx1: -1.043804,
            ppx2: -0.1445248,
            ppx3: -0.05834908,
            ppx4: 0.5164408,
            rbx1: 19.17497,
            rbx2: 20.88345,
            rbx3: 186.3893,
            rcx1: 0.9745473,
            rex1: -1.391459,
            rex2: -0.01822521,
            rhx1: 0.004350566,
            qsy1: 0.01,
            qsy3: 0.0004,
            qsy4: 4.0e-5,
            qsy7: 0.85,
            qsy8: -0.4,
            pcy1: 1.51362,
            pdy1: 1.0184,
            pdy2: -0.1376684,
            pdy3: -2.07028,
            pey1: -0.1997542,
            pey2: -0.2730998,
            pey3: 0.7816533,
            pey4: -49.90555,
            pey5: 421.1211,
            pky1: 27.42326,
            pky2: 3.660821,
            pky3: 1.050907,
            pky4: -3.267949,
            pky5: -46.5806,
            pky6: -1.12701,
            pky7: 0.2665448,
            phy1: 0.001188589,
            phy2: 0.001651839,
            pvy1: 0.0015324,
            pvy2: 0.02691737,
            pvy3: -0.3358372,
            pvy4: -0.2041698,
            ppy1: 0.4181535,
            ppy2: 1.079097,
            ppy3: 0.06690019,
            ppy4: -0.105666,
            ppy5: -0.9813187,
            rby1: 12.73772,
            rby2: 7.913673,
            rby3: -0.03253477,
            rby4: 204.4072,
            rcy1: 1.051648,
            rey1: 0.4418564,
            rey2: 0.2567172,
            rhy1: -0.003168291,
            rhy2: 0.00764814,
            rvy1: 1.239357,
            rvy2: 1.324959,
            rvy3: 121.1284,
            rvy4: 60.79708,
            rvy5: -0.006051855,
            rvy6: -379.9409,
            qbz1: 9.897022,
            qbz2: 1.550212,
            qbz3: -0.7998651,
            qbz4: 2.158364,
            qbz5: 1.034309,
            qbz9: -19.5158,
            qbz10: 0.2301734,
            qcz1: 1.105481,
            qdz1: 0.08431013,
            qdz2: 0.009590398,
            qdz3: -0.5877852,
            qdz4: -1.030905,
            qdz6: 0.004007491,
            qdz7: -0.0008693723,
            qdz8: -0.5149835,
            qdz9: -0.1933023,
            qdz10: 3.648444,
            qdz11: 4.637808,
            qez1: -15.70797,
            qez2: 18.45145,
            qez3: -10.33232,
            qez4: 0.525326,
            qez5: 1.020509,
            qhz1: -0.000490007,
            qhz2: 0.00512469,
            qhz4: 0.2817258,
            ppz1: 0.8521928,
            ppz2: -0.06776439,
            ssz1: -0.04113793,
            ssz2: 0.03075097,
            ssz3: 1.053735,
            ssz4: -0.6646333,
            ..Self::NEUTRAL
        }
    }

    /// The same normalised tyre with another free radius and nominal load: lengths
    /// scale with the radius, forces with the load and stiffnesses with load per length.
    pub fn scaled(&self, unloaded_radius: Real, fnomin: Real) -> Self {
        let length = unloaded_radius / self.unloaded_radius;
        let load = fnomin / self.fnomin;
        Self {
            unloaded_radius,
            width: self.width * length,
            fnomin,
            fzmin: self.fzmin * load,
            fzmax: self.fzmax * load,
            vertical_stiffness: self.vertical_stiffness * load / length,
            longitudinal_stiffness: self.longitudinal_stiffness * load / length,
            lateral_stiffness: self.lateral_stiffness * load / length,
            ..*self
        }
    }
}

/// MATLAB-style sign: zero maps to zero.
fn sign0(x: Real) -> Real {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// Sign that maps zero to one.
fn sign1(x: Real) -> Real {
    if x < 0.0 { -1.0 } else { 1.0 }
}

/// `sin(C atan(B x - E (B x - atan(B x))))`.
fn shape_sin(b: Real, c: Real, e: Real, x: Real) -> Real {
    (c * (b * x - e * (b * x - (b * x).atan())).atan()).sin()
}

/// `cos(C atan(B x - E (B x - atan(B x))))`.
fn shape_cos(b: Real, c: Real, e: Real, x: Real) -> Real {
    (c * (b * x - e * (b * x - (b * x).atan())).atan()).cos()
}

/// Pure lateral force at one camber, with the terms the aligning moment reuses.
struct Lateral {
    fy0: Real,
    muy: Real,
    kya: Real,
    shy: Real,
    svy: Real,
    by: Real,
    cy: Real,
}

/// Operating point after limits, with the normalised increments.
struct Point {
    fz: Real,
    fz_unlimited: Real,
    kappa: Real,
    alpha_star: Real,
    gamma: Real,
    gamma_star: Real,
    vx: Real,
    p: Real,
    dfz: Real,
    dpi: Real,
    alpha_prime: Real,
    fz0p: Real,
    lmux: Real,
    lmuy: Real,
}

/// Magic Formula 6.1 tyre: steady-state combined slip with camber, load and
/// inflation-pressure sensitivity, aligning and rolling-resistance moments.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MagicFormula {
    pub coefficients: MfCoefficients,
}

impl MagicFormula {
    pub const fn new(coefficients: MfCoefficients) -> Self {
        Self { coefficients }
    }

    fn point(&self, s: &TireSlip) -> Point {
        let c = &self.coefficients;
        let fz_unlimited = s.fz.max(0.0);
        let fz = fz_unlimited.min(c.fzmax);
        let kappa = s.kappa.clamp(c.kpumin, c.kpumax);
        let alpha = s.alpha.clamp(c.alpmin, c.alpmax);
        let gamma = s.gamma.clamp(c.cammin, c.cammax);
        let p = s.pressure.unwrap_or(c.inflpres).clamp(c.presmin, c.presmax);
        let fz0p = c.lfzo * c.fnomin;
        let vsy = alpha.tan() * s.vx.abs();
        let vc = (s.vx * s.vx + vsy * vsy).sqrt();
        let friction = s.friction.max(0.0);
        Point {
            fz,
            fz_unlimited,
            kappa,
            alpha_star: alpha.tan() * sign0(s.vx),
            gamma,
            gamma_star: gamma.sin(),
            vx: s.vx,
            p,
            dfz: (fz - fz0p) / fz0p,
            dpi: (p - c.nompres) / c.nompres,
            alpha_prime: (s.vx / (vc + EPS * sign1(vc))).acos(),
            fz0p,
            lmux: c.lmux * friction,
            lmuy: c.lmuy * friction,
        }
    }

    fn mux(&self, q: &Point) -> Real {
        let c = &self.coefficients;
        if q.fz == 0.0 {
            return 0.0;
        }
        (c.pdx1 + c.pdx2 * q.dfz)
            * (1.0 + c.ppx3 * q.dpi + c.ppx4 * q.dpi * q.dpi)
            * (1.0 - c.pdx3 * q.gamma * q.gamma)
            * q.lmux
    }

    fn fx0(&self, q: &Point) -> (Real, Real) {
        let c = &self.coefficients;
        let (dfz, dpi) = (q.dfz, q.dpi);
        let cx = c.pcx1 * c.lcx;
        let dx = self.mux(q) * q.fz;
        let kxk = q.fz
            * (c.pkx1 + c.pkx2 * dfz)
            * (c.pkx3 * dfz).exp()
            * (1.0 + c.ppx1 * dpi + c.ppx2 * dpi * dpi)
            * c.lkx;
        let bx = kxk / (cx * dx + EPS * sign1(dx));
        let shx = (c.phx1 + c.phx2 * dfz) * c.lhx;
        let svx = q.fz * (c.pvx1 + c.pvx2 * dfz) * c.lvx * q.lmux;
        let kx = q.kappa + shx;
        let ex =
            ((c.pex1 + c.pex2 * dfz + c.pex3 * dfz * dfz) * (1.0 - c.pex4 * sign0(kx)) * c.lex)
                .min(1.0);
        let fx0 = dx * shape_sin(bx, cx, ex, kx) + svx;
        (if q.vx < 0.0 { -fx0 } else { fx0 }, kxk)
    }

    fn fy0(&self, q: &Point, gamma_star: Real) -> Lateral {
        let c = &self.coefficients;
        let (fz, dfz, dpi, fz0p) = (q.fz, q.dfz, q.dpi, q.fz0p);
        let g2 = gamma_star * gamma_star;
        let kya = c.pky1
            * fz0p
            * (1.0 + c.ppy1 * dpi)
            * (1.0 - c.pky3 * gamma_star.abs())
            * (c.pky4 * ((fz / fz0p) / ((c.pky2 + c.pky5 * g2) * (1.0 + c.ppy2 * dpi))).atan())
                .sin()
            * c.lky;
        let svyg = fz * (c.pvy3 + c.pvy4 * dfz) * gamma_star * c.lkyc * q.lmuy;
        let kyg0 = fz * (c.pky6 + c.pky7 * dfz) * (1.0 + c.ppy5 * dpi) * c.lkyc;
        let shy =
            (c.phy1 + c.phy2 * dfz) * c.lhy + (kyg0 * gamma_star - svyg) / (kya + EPS * sign1(kya));
        let svy = fz * (c.pvy1 + c.pvy2 * dfz) * c.lvy * q.lmuy + svyg;
        let alphay = q.alpha_star + shy;
        let cy = c.pcy1 * c.lcy;
        let muy = if fz == 0.0 {
            0.0
        } else {
            (c.pdy1 + c.pdy2 * dfz)
                * (1.0 + c.ppy3 * dpi + c.ppy4 * dpi * dpi)
                * (1.0 - c.pdy3 * g2)
                * q.lmuy
        };
        let dy = muy * fz;
        let ey = ((c.pey1 + c.pey2 * dfz)
            * (1.0 + c.pey5 * g2 - (c.pey3 + c.pey4 * gamma_star) * sign1(alphay))
            * c.ley)
            .min(1.0);
        let by = kya / (cy * dy + EPS * sign1(dy));
        let fy0 = dy * shape_sin(by, cy, ey, alphay) + svy;
        Lateral {
            fy0: if q.vx < 0.0 { -fy0 } else { fy0 },
            muy,
            kya,
            shy,
            svy,
            by,
            cy,
        }
    }

    fn gxa(&self, q: &Point) -> Real {
        let c = &self.coefficients;
        let exa = (c.rex1 + c.rex2 * q.dfz).min(1.0);
        let bxa = (c.rbx1 + c.rbx3 * q.gamma_star * q.gamma_star)
            * (c.rbx2 * q.kappa).atan().cos()
            * c.lxal;
        let at = |x: Real| shape_cos(bxa, c.rcx1, exa, x);
        at(q.alpha_star + c.rhx1) / at(c.rhx1)
    }

    fn gyk(&self, q: &Point, muy: Real) -> (Real, Real) {
        let c = &self.coefficients;
        let dvyk = muy
            * q.fz
            * (c.rvy1 + c.rvy2 * q.dfz + c.rvy3 * q.gamma_star)
            * (c.rvy4 * q.alpha_star).atan().cos();
        let svyk = dvyk * (c.rvy5 * (c.rvy6 * q.kappa).atan()).sin() * c.lvyka;
        let shyk = c.rhy1 + c.rhy2 * q.dfz;
        let eyk = (c.rey1 + c.rey2 * q.dfz).min(1.0);
        let byk = (c.rby1 + c.rby4 * q.gamma_star * q.gamma_star)
            * (c.rby2 * (q.alpha_star - c.rby3)).atan().cos()
            * c.lyka;
        let at = |x: Real| shape_cos(byk, c.rcy1, eyk, x);
        (at(q.kappa + shyk) / at(shyk), svyk)
    }

    fn my(&self, q: &Point, fx: Real) -> Real {
        let c = &self.coefficients;
        let fz0 = c.fnomin;
        let fz = if q.fz_unlimited < c.fzmin {
            q.fz_unlimited * q.fz_unlimited / c.fzmin
        } else {
            q.fz_unlimited
        };
        if q.vx == 0.0 {
            return 0.0;
        }
        let v = q.vx / c.longvl;
        let my = -c.unloaded_radius
            * fz0
            * c.lmy
            * (c.qsy1
                + c.qsy2 * fx / fz0
                + c.qsy3 * v.abs()
                + c.qsy4 * v.powi(4)
                + (c.qsy5 + c.qsy6 * fz / fz0) * q.gamma * q.gamma)
            * ((fz / fz0).powf(c.qsy7) * (q.p / c.nompres).powf(c.qsy8));
        let my = if q.vx < 0.0 { -my } else { my };
        let ramp = ((1.0 + q.kappa) * q.vx.abs() / c.vxlow).clamp(-1.0, 1.0);
        my * (ramp * PI / 2.0).sin()
    }

    /// Steady-state forces, also returning the longitudinal and cornering slip stiffness.
    pub fn evaluate(&self, s: &TireSlip) -> (TireForces, Real, Real) {
        let c = &self.coefficients;
        let q = self.point(s);
        let (fx0, kxk) = self.fx0(&q);
        let lat = self.fy0(&q, q.gamma_star);
        let fx = self.gxa(&q) * fx0;
        let (gyk, svyk) = self.gyk(&q, lat.muy);
        let fy = gyk * lat.fy0 + svyk;

        let (dfz, dpi, r0) = (q.dfz, q.dpi, c.unloaded_radius);
        let sht = c.qhz1 + c.qhz2 * dfz + (c.qhz3 + c.qhz4 * dfz) * q.gamma_star;
        let kya_p = lat.kya + EPS * sign1(lat.kya);
        let alphar = q.alpha_star + lat.shy + lat.svy / kya_p;
        let alphat = q.alpha_star + sht;
        let dt = (c.qdz1 + c.qdz2 * dfz)
            * (1.0 - c.ppz1 * dpi)
            * (1.0 + c.qdz3 * q.gamma + c.qdz4 * q.gamma * q.gamma)
            * q.fz
            * (r0 / q.fz0p)
            * c.ltr;
        let bt = (c.qbz1 + c.qbz2 * dfz + c.qbz3 * dfz * dfz)
            * (1.0 + c.qbz4 * q.gamma + c.qbz5 * q.gamma.abs())
            * c.lky
            / q.lmuy;
        let ct = c.qcz1;
        let et = ((c.qez1 + c.qez2 * dfz + c.qez3 * dfz * dfz)
            * (1.0 + (c.qez4 + c.qez5 * q.gamma_star) * (2.0 / PI) * (bt * ct * alphat).atan()))
        .min(1.0);
        let gs = q.gamma_star;
        let dr = q.fz
            * r0
            * ((c.qdz6 + c.qdz7 * dfz) * c.lres
                + ((c.qdz8 + c.qdz9 * dfz) * (1.0 + c.ppz2 * dpi)
                    + (c.qdz10 + c.qdz11 * dfz) * gs.abs())
                    * gs
                    * c.lkzc)
            * q.lmuy
            * sign0(q.vx)
            * q.alpha_star.cos();
        let br = c.qbz9 * c.lky / q.lmuy + c.qbz10 * lat.by * lat.cy;
        let ratio = kxk / kya_p;
        let equivalent = |a: Real| {
            (a.tan().powi(2) + ratio * ratio * q.kappa * q.kappa)
                .sqrt()
                .atan()
                * sign0(a)
        };
        let alphar_eq = equivalent(alphar);
        let alphat_eq = equivalent(alphat);
        let s_arm =
            r0 * (c.ssz1 + c.ssz2 * fy / c.fnomin + (c.ssz3 + c.ssz4 * dfz) * q.gamma) * c.ls;
        let mzr = dr * (br * alphar_eq).atan().cos();
        let fy_prime = gyk * self.fy0(&q, 0.0).fy0;
        let trail = dt * shape_cos(bt, ct, et, alphat_eq) * q.alpha_prime.cos() * c.lfzo;
        let mz = -trail * fy_prime + mzr + s_arm * fx;
        let my = self.my(&q, fx);
        (TireForces { fx, fy, mz, my }, kxk, lat.kya)
    }
}

impl TireModel for MagicFormula {
    fn forces(&self, slip: &TireSlip) -> TireForces {
        self.evaluate(slip).0
    }

    fn compliance(&self, slip: &TireSlip) -> TireCompliance {
        let c = &self.coefficients;
        let q = self.point(slip);
        let (_, kxk) = self.fx0(&q);
        let lat = self.fy0(&q, q.gamma_star);
        let cx = c.longitudinal_stiffness
            * (1.0 + c.pcfx1 * q.dfz + c.pcfx2 * q.dfz * q.dfz)
            * (1.0 + c.pcfx3 * q.dpi);
        let cy = c.lateral_stiffness
            * (1.0 + c.pcfy1 * q.dfz + c.pcfy2 * q.dfz * q.dfz)
            * (1.0 + c.pcfy3 * q.dpi);
        TireCompliance {
            slip_stiffness: [kxk.abs(), lat.kya.abs()],
            relaxation_length: [(kxk / cx).abs(), (lat.kya / cy).abs()],
            grip: self.mux(&q).max(lat.muy) * q.fz,
        }
    }

    fn low_speed(&self) -> Real {
        self.coefficients.vxlow
    }

    fn params(&self) -> Option<TireParams> {
        Some(TireParams::MagicFormula(Box::new(self.coefficients)))
    }
}
