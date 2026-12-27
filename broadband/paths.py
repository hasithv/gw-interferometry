"""Scalar path sums. No optical matrix, mechanical matrix or fitted coefficients.
Only input is the Kat component list. DC is solved again for every setting.
Only the differential motion is retained. GW forcing here is in the two arms.
"""

import numpy as np

c = 299792458.0
k = 2 * np.pi / 1.064e-6


class Paths:
    def __init__(self, kat):
        self.a = {a[1]: a for a in kat if a[0] in ("m1", "bs1", "l", "sq", "s")}
        self.mass = np.array([float(a[3]) for a in kat if a[0] == "attr"][:4])
        self.mu = 1 / sum(1 / self.mass)
        self.V = np.array([1, 1, -1, -1]) * self.mu / self.mass
        self.dc = None
        self.dc = self.ray(0, 1, "all")

    def ray(self, f, s, mode):
        dc = self.dc

        def cc(x):
            return x if s == 1 else np.conj(x)

        def source(j):
            a = self.a[j]
            return cc(np.sqrt(float(a[2])) * np.exp(1j * np.deg2rad(float(a[4]))))

        def rt(j):
            a = self.a[j if type(j) == str else "M" + str(j)]
            T, L, phi = map(float, a[2:5])
            return (
                np.sqrt(1 - T - L)
                * np.exp(
                    2j * s * np.deg2rad(phi) * (1 if a[0] == "m1" else np.sqrt(0.5))
                ),
                s * 1j * np.sqrt(T),
            )

        omega = 2j * np.pi * f
        p = np.exp(-omega / c)
        P = np.exp(-4000 * omega / c)
        D = np.exp(-3000 * omega / c) if mode != "no_delay" else 1.0
        # left side. Columns are open test from M6, unit q (or DC pump), GW strain.
        e, j, h = np.eye(3, dtype=complex)

        def arm(i, sg, pump):
            u, v = rt(i)
            a, b = rt(i + 1)
            y = p**2 * pump * j if dc is None else 0 * e
            inj = np.zeros((4, 3), complex)
            g = inj.copy()
            if dc is not None:
                ai = cc(dc["arms"][i][0])
                J = np.array([1, -1, 1, -1]) * np.repeat(self.V[i - 1 : i + 1], 2)
                inj = (
                    2j
                    * k
                    * s
                    * np.outer(ai * J * [u, u.conjugate(), a, a.conjugate()], j)
                )
                g[[1, 3]] = (
                    1j
                    * k
                    * s
                    * sg
                    * 2000
                    * np.exp(-2000 * omega / c)
                    * np.sinc(4000 * f / c)
                    * np.outer(ai[[1, 3]], h)
                )
            l = inj[1] + u.conjugate() * g[1] + v * y
            z = inj[3] + a.conjugate() * g[3]
            den = 1 - u.conjugate() * a.conjugate() * P**2
            refl = a + b * b * P**2 * u.conjugate() / den
            src = p * (inj[2] + b * (g[3] + P * (l + u.conjugate() * P * z) / den))

            def fields(w):
                r = p * w
                B = (l + u.conjugate() * P * (z + b * r)) / den
                C = z + b * r + a.conjugate() * P * B
                ia = P * C + g[1]
                ib = P * B + g[3]
                return np.array([y, ia, r, ib]), np.array(
                    [u * y + v * ia + inj[0], B, a * r + b * ib + inj[2], C]
                )

            return p**2 * refl, src, fields

        rn, tn = rt("inputBS")
        X, sx, fieldx = arm(1, 1, rn * source("Pump"))
        Y, sy, fieldy = arm(3, -1, tn * source("Pump"))
        r, t = rt("BS1")
        m = p * p * rt(5)[0]
        V = r * r * X + t * t * m
        W = t * (r * X + r.conjugate() * m)
        U = t * t * X + r.conjugate() ** 2 * m
        north = (Y * (W * p * e + r * sx) + sy) / (1 - V * Y)
        east = p * (U * p * e + W * north + t * sx)
        A, a, ah = east
        armfields = {
            1: fieldx(r * north + t * p * e),
            3: fieldy(V * north + W * p * e + r * sx),
        }
        # filter viewed through its two exterior ports
        r7, t7 = rt(7)
        r8, t8 = rt(8)
        r9, t9 = rt(9)
        den = 1 - r7.conjugate() * r8.conjugate() * D**2
        f7 = r7 + t7**2 * r8.conjugate() * D**2 / den
        f8 = r8 + t8**2 * r7.conjugate() * D**2 / den
        f78 = t7 * t8 * D / den
        link = p**2 * rt("BS4")[0]
        g = link**2 * f7
        j78 = link * f78
        w = 1 - r9.conjugate() * g
        H = r9 + t9 * t9 * g / w
        J = t9 * j78 / w
        E = f8 + r9.conjugate() * j78**2 / w
        B = p**6 * rt("BS2")[0] * J
        out = p**6 * rt("BS2")[0] * H
        # M6 and nested recirculations
        R, T = rt(6)
        ell = 1 - R.conjugate() * B
        rho = R + T * T * B / ell
        tau = T / ell
        G = 1 / (1 - A * rho)
        if dc is None:
            u = G * rho * a
            arms = {
                i: tuple(x[:, 1] + u * x[:, 0] for x in pair)
                for i, pair in armfields.items()
            }
            return dict(arms=arms, u=u, v=tau * G * a)
        sq = cc(1j * np.exp(1j * np.deg2rad(90 + float(self.a["SQZ1"][4]))))
        b = p**4 * E * sq
        u = G * tau * b
        # balanced readout. Signal self-beat cancels at 50/50 to ppm.
        rr, tt = rt("BS3")
        meter = p * rr * (tt.conjugate() - tt) * source("L3").conjugate()
        bypass = meter * p**4 * J * sq
        prompt = meter * out * R.conjugate() / ell * b
        via = meter * out * tau * A * u
        d = bypass + prompt + via
        force = []
        for i, (aa, bb) in armfields.items():
            ia, ib = dc["arms"][i]
            force.extend(
                (
                    -(
                        cc(ia.conj())[:, None] * aa + cc(ib.conj())[:, None] * bb
                    ).reshape(2, 2, 3)
                    * np.array([1, -1])[None, :, None]
                ).sum(1)
                / c
            )
        L, bare, fh = self.V @ np.array(force)
        kp = -L * a * R / (1 - A * R)
        kt = -L * a * G * rho
        coeff = G * rho
        if mode == "no_filter_push":
            coeff = R / (1 - A * R)
        if mode == "no_prompt_push":
            coeff = G * rho - R / (1 - A * R)
        if mode == "one_return":
            coeff = rho
        if mode == "one_bounce":
            coeff = R + T * T * B
        if mode == "no_return":
            coeff = 0
        if mode == "no_M9_recycle":
            br = p**6 * rt("BS2")[0] * t9 * j78
            rb = R + T * T * br / (1 - R.conjugate() * br)
            coeff = rb / (1 - A * rb)
        return dict(
            A=A,
            M5=p * p * r.conjugate() ** 2 * m,
            X=p * p * t * t * X,
            Y=p * p * W * W * Y / (1 - V * Y),
            B=B,
            R=R,
            loop=A * rho,
            ell=ell,
            det=1 - A * rho,
            rho=rho,
            tau=tau,
            G=G,
            b=b,
            u=u,
            a=a,
            L=L,
            K0=-bare,
            Kp=kp,
            Kf=kt - kp,
            K=-bare - L * a * coeff,
            C=meter * out * tau * G * a,
            F=L * u,
            d=d,
            bypass=bypass,
            prompt=prompt,
            via=via,
            dh=meter * out * tau * G * ah,
            Fh=fh + L * G * rho * ah,
            echo=rho * G,
            **{"F" + str(i + 1): row[0] * u for i, row in enumerate(force)},
        )

    def solve(self, f, mode="all"):
        up = self.ray(f, 1, mode)
        lo = self.ray(f, -1, mode)
        q = {k: v + lo[k] for k, v in up.items()}
        z = 1j * f
        q["Z"] = Z = (
            self.mu
            * (2 * np.pi) ** 2
            * (
                0.95**2 * (1 + 1j * 1e-10)
                + z * z
                + 0.07 * z * np.exp(-2 * np.pi * z * 0.00025) / (1 + z / 4) ** 3
            )
        )
        q["res"] = 1 / (Z + q["K"])
        q["m"] = q["C"] * q["F"] * q["res"]
        q["H"] = q["dh"] + q["C"] * q["Fh"] * q["res"]
        q["ratio"] = -q["m"] / q["d"]
        q["up"] = up
        q["lo"] = lo
        return q
