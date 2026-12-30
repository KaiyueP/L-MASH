"""TC-only driver for the signed spectral Lindblad--MASH extension.

The excited MASH space is unchanged. An absorbing ground branch adds one output
state. See docs/tc_lindblad_mash.tex for the derivation and limitations.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def enabled(filename="tc_params_AU.npz"):
    with np.load(filename, allow_pickle=False) as parameters:
        return "cavity_loss_rates_au" in parameters.files


def loss_components(c, rates, dt, alpha):
    """Independent NumPy form of the signed loss identity, for validation.

    Returns R and r such that the full amplitude-damped kernel is
    sum_j eigenvalue_j(R) K(eigenvector_j(R)) + r |G><G|.
    """
    c = np.asarray(c, dtype=np.complex128)
    rates = np.asarray(rates, dtype=float)
    if c.ndim != 1 or not 0 < rates.size <= c.size:
        raise ValueError("Expected a vector c and at least one cavity rate.")
    if not np.all(np.isfinite(rates)) or np.any(rates < 0) or not np.isfinite(dt) or dt < 0:
        raise ValueError("Rates and dt must be finite and non-negative.")
    b = (1.0-alpha)/c.size
    damping = np.ones(c.size)
    damping[-rates.size:] = np.exp(-0.5*rates*dt)
    # expm1 avoids cancellation in the independent validation implementation.
    removed = -np.expm1(-rates*dt)
    r = float(np.dot(removed, alpha*np.abs(c[-rates.size:])**2+b))
    v = damping*c
    matrix = np.outer(v, v.conj())
    matrix += np.diag(b/alpha*(damping**2-(1.0-r)))
    return matrix, r


def _metadata(args, ns, nf, rates, eg):
    fields = ("basis", "init", "initbasis", "nucsamp", "elsamp", "beta", "dt",
              "nt", "npar", "rho", "ead", "boltzinit", "units", "tc_frozen")
    meta = {name: getattr(args, name) for name in fields}
    if getattr(args, "tc_det_ground", False):
        meta["tc_det_ground"] = True
    if args.initvec is not None:
        meta["initvec_sha256"] = hashlib.sha256(Path(args.initvec).read_bytes()).hexdigest()
    meta.update(format="tc-signed-spectral-v1", ns=int(ns), nf=int(nf),
                seed=12345 if args.seed is None else int(args.seed),
                rates_au=rates.tolist(), ground_energy_au=float(eg),
                parameter_sha256=hashlib.sha256(Path("tc_params_AU.npz").read_bytes()).hexdigest())
    return meta


def _save_checkpoint(filename, meta, sums, attempted):
    path = Path(filename)
    temporary = path.with_name(path.name+".tmp.npz")
    np.savez(temporary, meta=np.array(json.dumps(meta, sort_keys=True)),
             attempted=np.int64(attempted), **sums)
    os.replace(temporary, path)


def _write_outputs(args, times, sums, count, rates, ns, eg):
    import model
    count = max(1, count)
    mean = sums["pop"]/count
    model.savedata(mean, times, args, "pop")
    second = sums["moments"][:, :ns+1]/count
    se = np.sqrt(np.maximum(0, second-mean**2)/max(1, count-1))
    model.savedata(se, times, args, "pop_stderr")
    weight_moments = sums["moments"][:, ns+1:]/count
    mean_w, mean_absw, mean_w2 = weight_moments.T
    trace_se = np.sqrt(np.maximum(0, mean_w2-mean_w**2)/max(1, count-1))
    ess = count*mean_w**2/np.maximum(mean_w2, np.finfo(float).tiny)
    tout = times/model.fs if args.units in ("fs", "cmm1") else times
    np.savetxt("tc_statistics.out", np.column_stack((tout,mean_w,mean_absw,mean_w2,trace_se,ess)),
               header="time mean_weight mean_abs_weight mean_weight_squared trace_stderr signed_ESS")
    # Photon projectors are diagonal only in the original site/diabatic basis.
    if args.basis in ("site", "dia"):
        emission = mean[:, ns-len(rates):ns]@rates
        np.savetxt("tc_loss.out", np.column_stack((tout,mean[:,-1],mean[:,:ns].sum(axis=1),emission)),
                   header="time P_G P_excited emission_rate_per_atomic_time")
    if args.ead:
        model.savedata(np.column_stack((sums["ead"],sums["v0"]))/count,times,args,"Ead")
    if args.rho:
        model.save_density_matrix(sums["rho_re"]/count,sums["rho_im"]/count,times,args,"rho")
    np.savetxt("log.out", np.array([count,count,0],dtype=np.int64),fmt="%i")
    layout = dict(method="TC signed spectral Lindblad--MASH (experimental nuclear extension)",
                  excited_mapping_states=ns, ground_index=ns, ground_energy_au=eg,
                  cavity_indices=list(range(ns-len(rates),ns)),
                  cavity_index_basis="original exciton/cavity basis (not sorted adiabatic indices)",
                  cavity_loss_rates_au=rates.tolist(),
                  output_ground_position="last, in every output basis",
                  density_convention="rho[n,m] = c[n] conjugate(c[m]) in the excited mapping kernel",
                  normalization="arithmetic mean over all trajectories, including signed ground branches")
    Path("tc_layout.json").write_text(json.dumps(layout,indent=2)+"\n")


def run(args, comm=None):
    import model
    from src import mashf90
    rank = comm.Get_rank() if comm is not None else 0
    size = comm.Get_size() if comm is not None else 1
    if args.npar > 1:
        os.environ.setdefault("OMP_NUM_THREADS",str(args.npar))
    for variable in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(variable,"1")
    if args.obstyp != "pop" or args.debug:
        raise ValueError("TC Lindblad currently supports -obstyp pop (including -rho/-ead). "
                         "Use validation/validate_tc_lindblad.py instead of -debug.")
    if args.disorder != "none":
        raise ValueError("TC Lindblad requires -disorder none.")
    if args.initstates is not None or args.initpops is not None:
        raise ValueError("Custom initial mixtures are not implemented for TC; use -init, -initvec or -boltzinit.")
    if not np.isfinite(args.tc_loss_scale) or args.tc_loss_scale < 0:
        raise ValueError("-tc_loss_scale must be finite and non-negative.")
    if (args.ntraj is None or args.nt is None or args.npar < 1 or args.ntraj < 1
            or args.nt < 0 or not np.isfinite(args.dt) or args.dt <= 0):
        raise ValueError("Require npar,ntraj,dt > 0 and nt >= 0.")
    deterministic = getattr(args, "tc_det_ground", False)
    if deterministic and args.ead:
        raise ValueError("-tc_det_ground does not propagate ground nuclear paths; omit -ead.")
    mass,omega,nf,ns = model.setup_model(args)
    if ns < 2:
        raise ValueError("The existing multistate MASH estimator requires at least two excited states.")
    if args.initvec is not None:
        model.parse_init_vector(args,ns)
    elif args.init is None or not 0 <= args.init <= ns:
        raise ValueError(f"TC initial state must be 0..{ns}; {ns} is the absorbing ground state.")
    if args.boltzinit and args.init == ns:
        raise ValueError("-boltzinit must select a QD block, not G.")
    if not hasattr(mashf90,"runpar_tc_lindblad"):
        raise RuntimeError("The Fortran extension predates TC Lindblad. Rebuild it (see validation/README.md).")
    rates = np.asarray(model.tc_loss_rates_au*args.tc_loss_scale,dtype=float)
    if not np.all(np.isfinite(rates)):
        raise ValueError("Scaled TC loss rates overflowed.")
    eg = model.tc_ground_energy_au
    mashf90.init_mash(args.beta)
    meta = _metadata(args,ns,nf,rates,eg)
    times = np.arange(args.nt+1)*args.dt
    shape = (args.nt+1,ns+1)
    initial = dict(pop=np.zeros(shape),ead=np.zeros(args.nt+1),v0=np.zeros(args.nt+1),
                   moments=np.zeros((args.nt+1,ns+4)))
    if args.rho:
        initial.update(rho_re=np.zeros((args.nt+1,ns+1,ns+1)),
                       rho_im=np.zeros((args.nt+1,ns+1,ns+1)))
    attempted = 0
    checkpoint_error = None
    if rank == 0 and args.restart:
        try:
            if not Path(args.ckptfile).is_file():
                raise ValueError(f"Checkpoint does not exist: {args.ckptfile}")
            with np.load(args.ckptfile,allow_pickle=False) as saved:
                if json.loads(str(saved["meta"])) != meta:
                    raise ValueError("TC checkpoint physics/options differ; use a new checkpoint file.")
                attempted = int(saved["attempted"])
                if attempted < 0 or attempted % args.npar:
                    raise ValueError("TC checkpoint trajectory count is not batch-aligned.")
                for key,value in initial.items():
                    array = saved[key]
                    if array.shape != value.shape or not np.all(np.isfinite(array)):
                        raise ValueError(f"Invalid TC checkpoint array: {key}")
                    initial[key] = array.copy()
        except Exception as error:
            checkpoint_error = str(error)
    if comm is not None:
        checkpoint_error = comm.bcast(checkpoint_error,root=0)
        attempted = comm.bcast(attempted,root=0)
    if checkpoint_error:
        raise RuntimeError(checkpoint_error)
    target_batches = args.ntraj//args.npar
    if target_batches < 1:
        raise ValueError("ntraj must contain at least one full npar batch.")
    done_batches = attempted//args.npar
    remaining = max(0,target_batches-done_batches)
    local = {key:np.zeros_like(value) for key,value in initial.items()}
    reps = dict(site="d",dia="d",exc="e",adia="a")
    nrho = ns+1 if args.rho else 1
    initial_ground = np.full(args.npar,int(args.initvec is None and args.init == ns),dtype=np.int32)
    if rank == 0:
        print(f"[TC Lindblad] {ns} excited mapping states + absorbing G (output index {ns})",flush=True)
        print(f"[TC Lindblad] bare-cavity population loss rates [au^-1]: {rates}",flush=True)
        print("[TC Lindblad] signed weights; populations use trajectory-count normalization.",flush=True)
        if args.ntraj % args.npar:
            print(f"[TC Lindblad] effective target: {target_batches*args.npar} trajectories",flush=True)
    interval = max(1,int(np.ceil(args.ckptfrac*max(1,target_batches))))
    next_checkpoint = (done_batches//interval+1)*interval

    def collect():
        total = {}
        for key,value in local.items():
            if comm is not None and size > 1:
                reduced = np.empty_like(value) if rank == 0 else None
                comm.Reduce(value,reduced,root=0)
            else:
                reduced = value.copy()
            if rank == 0:
                total[key] = initial[key]+reduced
        return total

    def persist(total,count,checkpoint):
        error_message = None
        if rank == 0:
            try:
                _write_outputs(args,times,total,count,rates,ns,eg)
                if checkpoint:
                    _save_checkpoint(args.ckptfile,meta,total,count)
            except Exception as error:
                error_message = f"TC output/checkpoint write failed: {error}"
        if comm is not None:
            error_message = comm.bcast(error_message,root=0)
        if error_message:
            raise RuntimeError(error_message)

    for step in range((remaining+size-1)//size):
        batch = done_batches+step*size+rank
        error_message = None
        if batch < target_batches:
            try:
                # Absolute batch IDs avoid reusing samples when restarting or changing MPI rank count.
                np.random.seed((meta["seed"]+1000003*batch) % 2**32)
                q,p,qe,pe = model.sample(args,mass,omega,nf,ns)
                seeds = np.random.randint(1,2147483647,size=args.npar,dtype=np.int64)
                result = mashf90.runpar_tc_lindblad(
                    q,p,qe,pe,initial_ground,rates,eg,seeds,reps[args.basis],args.dt,
                    int(args.tc_frozen),nrho,args.nt,nf,ns,args.npar,len(rates),
                    **({"det_ground": 1} if deterministic else {}))
                bt,ead,v0,moments,rhore,rhoim,ierr = result
                if np.any(ierr):
                    raise RuntimeError(f"Fortran trajectory error codes: {np.unique(ierr[ierr != 0]).tolist()}")
                values = dict(pop=bt,ead=ead,v0=v0,moments=moments)
                if args.rho:
                    values.update(rho_re=rhore,rho_im=rhoim)
                if not all(np.all(np.isfinite(v)) for v in values.values()):
                    raise RuntimeError("Non-finite signed observables; do not discard or clip these trajectories.")
                for key,value in values.items():
                    local[key] += value
            except Exception as error:
                error_message = f"batch {batch}, rank {rank}: {error}"
        errors = comm.allgather(error_message) if comm is not None else [error_message]
        errors = [error for error in errors if error]
        if errors:
            raise RuntimeError("TC run stopped without dropping failed trajectories: "+"; ".join(errors))
        completed = min(target_batches,done_batches+(step+1)*size)
        if args.ckpt and args.ckptfrac > 0 and completed >= next_checkpoint:
            total = collect()
            persist(total,completed*args.npar,True)
            if rank == 0:
                print(f"[TC checkpoint] {completed*args.npar} trajectories",flush=True)
            next_checkpoint = (completed//interval+1)*interval
    total = collect()
    count = max(attempted,target_batches*args.npar)
    persist(total,count,bool(args.ckpt))
    if rank == 0:
        print(f"[TC Lindblad] wrote {count} trajectories, including ground branches.",flush=True)
