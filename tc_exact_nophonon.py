#!/usr/bin/env python3
"""Exact phonon-free TC dynamics with cavity loss, for comparison with L-MASH.

Without phonons and in the single-excitation manifold, the absorbing ground
state G never feeds back, so the excited block evolves exactly under
H_eff = H - (i/2) sum_c kappa_c |c><c| and P_G = 1 - Tr(rho_exc).

Reads tc_params_AU.npz and writes pop.out, tc_loss.out (and rho.npz with -rho)
in the same layout as tc_lindblad.py: excited states first, G last.

Examples:
    python tc_exact_nophonon.py -initvec bright.npy -nt 410 -dt 40 -rho
    python tc_exact_nophonon.py -init 0 -nt 410 -dt 40 -units fs
"""
import argparse

import numpy as np
from scipy.linalg import expm

fs = 41.34136


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-params", default="tc_params_AU.npz")
    start = parser.add_mutually_exclusive_group(required=True)
    start.add_argument("-init", type=int, help="Initial excited state index (site basis).")
    start.add_argument("-initvec", help=".npy file with a real or complex initial vector of length ns.")
    parser.add_argument("-dt", type=float, default=40.0, help="Output time step in au (fs with -units fs).")
    parser.add_argument("-nt", type=int, required=True, help="Number of output steps.")
    parser.add_argument("-units", default="au", choices=["au", "fs"], help="Units of -dt and output times.")
    parser.add_argument("-basis", default="site", choices=["site", "exc"],
                        help="Output basis: site, or eigenbasis of ham_sys_AU (equal to adiabatic without phonons).")
    parser.add_argument("-tc_loss_scale", type=float, default=1.0)
    parser.add_argument("-rho", action="store_true", help="Also save rho.npz.")
    args = parser.parse_args()

    z = np.load(args.params)
    H = np.asarray(z["ham_sys_AU"].real, dtype=float)
    ns = H.shape[0]
    ncav = int(z["N_cavity"])
    rates = np.atleast_1d(np.asarray(z["cavity_loss_rates_au"], dtype=float)) * np.ones(ncav) * args.tc_loss_scale
    cav = np.arange(ns - ncav, ns)

    if args.initvec is not None:
        c0 = np.load(args.initvec).astype(complex).ravel()
        if c0.shape != (ns,):
            raise ValueError(f"-initvec must have length ns={ns}, got {c0.size}.")
    else:
        if not 0 <= args.init < ns:
            raise ValueError(f"-init must be in 0..{ns-1}.")
        c0 = np.zeros(ns, complex)
        c0[args.init] = 1.0
    c0 /= np.linalg.norm(c0)

    dt_au = args.dt * fs if args.units == "fs" else args.dt
    Heff = H.astype(complex)
    Heff[cav, cav] -= 0.5j * rates
    step = expm(-1j * Heff * dt_au)

    if args.basis == "exc":
        _, U = np.linalg.eigh(H)
    else:
        U = np.eye(ns)

    pops = np.empty((args.nt + 1, ns + 1))
    rho_out = np.zeros((args.nt + 1, ns + 1, ns + 1), complex) if args.rho else None
    emission = np.empty(args.nt + 1)
    c = c0.copy()
    for it in range(args.nt + 1):
        site_pop = np.abs(c) ** 2
        emission[it] = site_pop[cav] @ rates
        cb = U.T @ c
        pops[it, :ns] = np.abs(cb) ** 2
        pops[it, ns] = 1.0 - site_pop.sum()
        if args.rho:
            rho_out[it, :ns, :ns] = np.outer(cb, cb.conj())
            rho_out[it, ns, ns] = pops[it, ns]
        c = step @ c

    t_au = np.arange(args.nt + 1) * dt_au
    tout = t_au / fs if args.units == "fs" else t_au
    np.savetxt("pop.out", np.column_stack([tout, pops]))
    if args.basis == "site":
        np.savetxt("tc_loss.out", np.column_stack([tout, pops[:, ns], pops[:, :ns].sum(axis=1), emission]),
                   header="time P_G P_excited emission_rate_per_atomic_time")
    if args.rho:
        np.savez_compressed("rho.npz", time=tout, rho_re=rho_out.real, rho_im=rho_out.imag,
                            basis=np.array(args.basis), initbasis=np.array("dia"), units=np.array(args.units))
    print(f"ns={ns} (+G), cavities={cav.tolist()}, rates [au^-1]={rates}, wrote {args.nt+1} steps")


if __name__ == "__main__":
    main()
