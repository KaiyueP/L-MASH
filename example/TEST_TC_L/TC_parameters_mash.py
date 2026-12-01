import numpy as np

# ============================================================
# User settings for TC model
# ============================================================
# system setup
complex_mode = False
cavity_lifetime_fs = 500.0
nstate_per_qd = 4
N_cavity = 1

# Provide number of QDs and their types (same length as N_QD)
N_QD = 2
QD_list = [
	"3.0CdSe_2ML",
	"3.0CdSe_2ML",
]

# ------------------------------------------------------------
# Phonon mode selection (per QD)
# ------------------------------------------------------------
# mode_select:
#   "strong" — keep the top n_strong modes by coupling weight (legacy).
#   "hybrid" — keep top n_strong exactly, then bin the residual weak modes.
#   "bin"    — bin all modes (n_strong forced to 0).
#
# Residual binning uses bin_width_meV if set; otherwise n_bins.
# For hybrid/bin with no residual bins: set bin_width_meV=None and n_bins=0.
mode_select = "hybrid"   # "strong" | "hybrid" | "bin"
n_strong = 100           # exact strongest modes (ignored when mode_select=="bin")
n_bins = 0               # residual frequency bins (used if bin_width_meV is None)
bin_width_meV = 0.7     # e.g. 0.5; set None to use n_bins instead
# Ranking / binning matrix size (first nstate_rank excitonic states).
nstate_rank = 10

# Collective cavity coupling (eV). Each QD bright-dipole coupling is g_s_ref / sqrt(N_QD).
g_s_ref_eV = 20e-3
# Cavity frequency is set below to resonance with QD1 bright exciton (homo case).

# Fundamental constants and unit conversions
kb = 1.380649e-23
c = 3e8  # m/s
nmtoau = 18.8972598858  # 1 nm in Bohr
autoev = 27.2114079527  # 1 hartree in eV
evtoau = 1 / autoev
autoj = 4.3597447222071e-18  # 1 Hartree in J
jtoev = 6.2415091e18  # 1 J in eV
jtoau = jtoev * evtoau  # 1 J in au
evtoj = 1.602176565e-19  # 1 eV in J
hbar = 1.054571817e-34  # J·s
hbar_eV = 6.582119569e-16  # eV·s
C_light = 3e8  # m/s
C_au = C_light / 2.18769126364e6  # AU
autos = 2.4188843265857e-17
conv_factor_V = autos / np.sqrt(autoj)

QD_DATA_ROOT = "/pscratch/sd/k/kaiyuep/QD_data"
cavity_loss_rates_au = autos / (cavity_lifetime_fs * 1e-15)

if len(QD_list) != N_QD:
	raise ValueError(f"len(QD_list)={len(QD_list)} must equal N_QD={N_QD}.")
if N_QD < 1:
	raise ValueError("N_QD must be >= 1.")
if N_cavity != 1:
	raise ValueError("This parameter file builds exactly one cavity mode. Set N_cavity to 1.")


def _merge_mode_group(wi, Vi):
	"""Merge same-polarity modes: keep Σ V^2/ω^2, signs from weighted mean."""
	weight = np.einsum("kij->k", Vi**2 / wi[:, None, None]**2)
	if weight.sum() <= 0:
		return None, None
	w_eff = np.average(wi, weights=weight)
	# polarity within the group (little +/− cancellation by construction)
	s = np.average(Vi / wi[:, None, None]**2, axis=0, weights=weight)
	lam = np.sum(Vi**2 / wi[:, None, None]**2, axis=0)
	V_eff = w_eff * np.sign(s) * np.sqrt(np.maximum(lam, 0.0))
	V_eff[s == 0] = 0.0
	return w_eff, V_eff


def bin_phonon_modes(w, Vklq, nbins=None, bin_width_meV=None, split_sign=True):
	"""Bin nearby phonon modes by frequency into effective modes.

	Prefer bin_width_meV (same energy unit as plot sigma_meV). For a faithful
	J(ω) with Gaussian width sigma, use bin_width_meV <= sigma_meV.
	Magnitude from Σ V^2/ω^2; split_sign avoids +/− cancellation.
	"""
	if len(w) == 0:
		return np.array([]), np.zeros((0,) + Vklq.shape[1:])
	if nbins is None and bin_width_meV is None:
		raise ValueError("provide nbins or bin_width_meV")
	if bin_width_meV is not None:
		span_meV = (w.max() - w.min()) * hbar * jtoev * 1000
		nbins = max(1, int(np.ceil(span_meV / bin_width_meV)))
	if nbins <= 0:
		return np.array([]), np.zeros((0,) + Vklq.shape[1:])

	edges = np.linspace(w.min(), w.max(), nbins + 1)
	bin_id = np.digitize(w, edges[1:-1])

	w_out, V_out = [], []
	for i in range(nbins):
		mask = bin_id == i
		if not np.any(mask):
			continue
		wi, Vi = w[mask], Vklq[mask]
		weight = np.einsum("kij->k", Vi**2 / wi[:, None, None]**2)
		if weight.sum() <= 0:
			continue

		if not split_sign:
			groups = [np.ones(len(wi), dtype=bool)]
		else:
			k0 = int(np.argmax(weight))
			ref = Vi[k0].ravel()
			ref = ref / (np.linalg.norm(ref) + 1e-30)
			proj = Vi.reshape(len(wi), -1) @ ref
			groups = [proj >= 0, proj < 0]

		for g in groups:
			if not np.any(g):
				continue
			w_eff, V_eff = _merge_mode_group(wi[g], Vi[g])
			if w_eff is None:
				continue
			w_out.append(w_eff)
			V_out.append(V_eff)

	if not w_out:
		return np.array([]), np.zeros((0,) + Vklq.shape[1:])
	return np.array(w_out), np.array(V_out)


def load_hybrid_modes(
	qd_name,
	n_strong,
	n_bins=0,
	nstate=10,
	bin_width_meV=None,
):
	"""Keep strongest modes exactly; optionally bin residual weak modes.

	n_bins=0 and bin_width_meV=None → strong modes only.
	For J(ω) checks, set bin_width_meV <= plot sigma_meV (e.g. both 0.1).

	Returns
	-------
	w_SI, Vklq_SI, n_strong_kept
	"""
	w = np.loadtxt("%s/%s/w.dat" % (QD_DATA_ROOT, qd_name))[:, 1][6:] * 2 * np.pi * 1e12
	V = np.load("%s/%s/Vklq.npy" % (QD_DATA_ROOT, qd_name))[6:, :nstate, :nstate]

	strength = np.einsum("kij->k", V**2 / w[:, None, None]**2)
	order = np.argsort(strength)[::-1]


	n_strong = int(max(0, min(n_strong, len(order))))
	strong = order[:n_strong]
	weak = order[n_strong:]

	w_s, V_s = w[strong], V[strong]
	if bin_width_meV is None and n_bins <= 0:
		return w_s, V_s, n_strong

	w_b, V_b = bin_phonon_modes(
		w[weak],
		V[weak],
		nbins=n_bins if bin_width_meV is None else None,
		bin_width_meV=bin_width_meV,
		split_sign=True,
	)
	if len(w_b) == 0:
		return w_s, V_s, n_strong

	w_out = np.concatenate([w_s, w_b])
	V_out = np.concatenate([V_s, V_b], axis=0)
	return w_out, V_out, n_strong


def select_qd_modes(qd_name):
	"""Select eligible modes for one QD from strong and/or bin schemes."""
	if mode_select not in ("strong", "hybrid", "bin"):
		raise ValueError(
			f"mode_select={mode_select!r} must be 'strong', 'hybrid', or 'bin'."
		)

	n_s = 0 if mode_select == "bin" else n_strong
	do_bin = mode_select in ("hybrid", "bin")
	bw = bin_width_meV if do_bin else None
	nb = n_bins if do_bin else 0
	if mode_select == "strong":
		bw, nb = None, 0

	w_SI, Vklq_SI, n_s_kept = load_hybrid_modes(
		qd_name,
		n_strong=n_s,
		n_bins=nb,
		nstate=nstate_rank,
		bin_width_meV=bw,
	)
	n_bin_kept = len(w_SI) - n_s_kept
	print(
		f"  modes[{qd_name}]: select={mode_select}, "
		f"strong={n_s_kept}, bin={n_bin_kept}, total={len(w_SI)}"
		+ (f", bin_width={bin_width_meV} meV" if bw is not None else "")
		+ (f", n_bins={nb}" if bw is None and do_bin else "")
	)
	return w_SI, Vklq_SI, n_s_kept


def rotation_mat_func(v_initial, v_final):
	v_initial = v_initial / np.linalg.norm(v_initial)
	v_final = v_final / np.linalg.norm(v_final)
	axis = np.cross(v_initial, v_final)
	axis /= np.linalg.norm(axis) if not np.allclose(axis, 0) else 1.0
	cos_theta = np.dot(v_initial, v_final)
	angle = np.arccos(np.clip(cos_theta, -1.0, 1.0))
	ux, uy, uz = axis
	c_a = np.cos(angle)
	s_a = np.sin(angle)
	one_c = 1.0 - c_a
	return np.array([
		[c_a + ux**2 * one_c, ux * uy * one_c - uz * s_a, ux * uz * one_c + uy * s_a],
		[uy * ux * one_c + uz * s_a, c_a + uy**2 * one_c, uy * uz * one_c - ux * s_a],
		[uz * ux * one_c - uy * s_a, uz * uy * one_c + ux * s_a, c_a + uz**2 * one_c],
	])


def load_qd_data(qd_name):
	"""Load exciton energies, dipoles, and phonon block for one QD (AU where noted)."""
	ExcEn = np.array([
		line.strip().split()[1]
		for line in open("%s/%s/exciton.dat" % (QD_DATA_ROOT, qd_name), "r")
	]).astype(float)[:nstate_per_qd]

	dipole_data = np.loadtxt(
		"%s/%s/intElecDipoleMoments.dat" % (QD_DATA_ROOT, qd_name),
		dtype=float,
		comments="#",
	)
	DipoMom = dipole_data[:nstate_per_qd, 3:]
	mu = np.sqrt(dipole_data[:nstate_per_qd, 2])

	w_SI_block, Vklq_SI_block, n_strong_kept = select_qd_modes(qd_name)
	Vklq_SI_block = Vklq_SI_block[:, :nstate_per_qd, :nstate_per_qd]
	w_AU_block = w_SI_block * autos
	Vklq_AU_block = Vklq_SI_block * conv_factor_V
	return {
		"name": qd_name,
		"ExcEn": ExcEn,
		"DipoMom": DipoMom,
		"mu": mu,
		"w_SI_block": w_SI_block,
		"Vklq_SI_block": Vklq_SI_block,
		"w_AU_block": w_AU_block,
		"Vklq_AU_block": Vklq_AU_block,
		"n_strong": n_strong_kept,
		"nmode": len(w_SI_block),
	}


# ------------------------------------------------------------
# Load all QDs
# ------------------------------------------------------------
print(f"Mode selection: mode_select={mode_select}, n_strong={n_strong}, "
	  f"n_bins={n_bins}, bin_width_meV={bin_width_meV}")
qd_data = [load_qd_data(name) for name in QD_list]
nmode_per_qd_list = [qd["nmode"] for qd in qd_data]
if len(set(nmode_per_qd_list)) != 1:
	print(f"Warning: QDs have different mode counts: {nmode_per_qd_list}")
nmode_per_qd = nmode_per_qd_list[0]

# Resonance: cavity on QD1 bright exciton (largest |mu| within nstate_per_qd).
bright0 = int(np.argmax(qd_data[0]["mu"]))
E_cavity = qd_data[0]["ExcEn"][bright0]  # already Ha
E_c_eV = E_cavity * autoev
g_s_ref = g_s_ref_eV * evtoau
print(
	f"Resonance: E_c = {E_c_eV:.6f} eV "
	f"(QD1 bright state {bright0}, E_bright = {E_c_eV:.6f} eV)"
)

# Reorganization energies (eV), one file per QD
for i_qd, qd in enumerate(qd_data, start=1):
	lmd = np.einsum(
		"kij->ij",
		qd["Vklq_SI_block"]**2 / qd["w_SI_block"][:, None, None]**2 / 2,
	) * jtoev
	np.savetxt("lmd%d_nm.dat" % i_qd, lmd, fmt="%.16f")

# ============================================================
# Build TC single-excitation Hamiltonian in atomic units
# State ordering: [QD1 states, QD2 states, ..., cavity]
# ============================================================
ns_qd = N_QD * nstate_per_qd
ns = N_cavity + ns_qd
if complex_mode:
	print("Using complex mode, complex ham_sys_AU, but error may rise due to MASH real-valued expectation of coupling.")
else:
	print("Using real mode, real ham_sys_AU")

# Orient every QD the same way: align its largest |mu| dipole to +z (cavity E).
e_cav = np.array([0.0, 0.0, 1.0])
orien_dipoles = []
bright_indices = []
for i_qd, qd in enumerate(qd_data):
	bright_idx = int(np.argmax(qd["mu"]))
	bright_indices.append(bright_idx)
	R = rotation_mat_func(qd["DipoMom"][bright_idx], qd["mu"][bright_idx] * e_cav)
	orien = (R @ qd["DipoMom"].T).T
	orien_dipoles.append(orien)
	print(f"Orientation: QD{i_qd + 1} ({qd['name']}) bright state={bright_idx} -> +z")

# Per-QD bright coupling = collective g / sqrt(N); cs_const scales all |mu_z| for every QD.
g_single = g_s_ref / np.sqrt(N_QD)
cs_const = g_single / qd_data[0]["mu"][bright_indices[0]]
print(
	f"Collective g_s_ref = {g_s_ref_eV*1e3:.6g} meV; "
	f"per-QD g = g_s_ref/sqrt(N_QD) = {g_s_ref_eV/np.sqrt(N_QD)*1e3:.6g} meV"
)

ExcEn_all = np.concatenate([qd["ExcEn"] for qd in qd_data])
Egn = np.concatenate((ExcEn_all, [E_cavity]))
ham_sys_AU = np.diag(Egn).astype(complex if complex_mode else float)

cavity_idx = ns_qd


def qd_slice(i_qd):
	s0 = i_qd * nstate_per_qd
	return slice(s0, s0 + nstate_per_qd)


# Cavity-QD couplings (atomic units)
for i_qd, orien in enumerate(orien_dipoles):
	s = qd_slice(i_qd)
	coup = np.abs(cs_const * orien[:nstate_per_qd, 2])
	ham_sys_AU[cavity_idx, s] = ham_sys_AU[s, cavity_idx] = coup

# No classical dipole-dipole QD-QD coupling in this withoutDD Hamiltonian.

############## DSE ################
# Dipole self-energy in atomic units for arbitrary N_QD.
dse_list = [cs_const * orien[:nstate_per_qd, 2] for orien in orien_dipoles]
ham_sys_AU[cavity_idx, cavity_idx] += sum(np.sum(dse**2 / E_cavity) for dse in dse_list)
for a in range(N_QD):
	for b in range(N_QD):
		sa = qd_slice(a)
		sb = qd_slice(b)
		ham_sys_AU[sa, sb] = ham_sys_AU[sa, sb] + np.outer(dse_list[a], dse_list[b]) / E_cavity
##################### DSE ####################


# ============================================================
# Build QD-local baths: each QD gets its own local phonon block.
# Cavity states remain phonon-free.
# Modes may be a mix of exact strong modes + frequency-binned residuals.
# ============================================================
mode_offsets = np.cumsum([0] + nmode_per_qd_list[:-1])
nw = int(sum(nmode_per_qd_list))
w_AU = np.concatenate([qd["w_AU_block"] for qd in qd_data], axis=0)
Vklq_AU = np.zeros((nw, ns, ns), dtype=float)
mode_owner = np.zeros(nw, dtype=np.int32)

for i_qd, qd in enumerate(qd_data):
	m0 = int(mode_offsets[i_qd])
	m1 = m0 + qd["nmode"]
	s0 = i_qd * nstate_per_qd
	s1 = s0 + nstate_per_qd
	Vklq_AU[m0:m1, s0:s1, s0:s1] = qd["Vklq_AU_block"]
	mode_owner[m0:m1] = i_qd + 1  # 1-based QD id

# Core TC payload only: system H, modes (w, V), and which QD owns each mode.
np.savez(
	"tc_params_AU.npz",
	ham_sys_AU=ham_sys_AU,
	w_AU=w_AU,
	Vklq_AU=Vklq_AU,
	mode_owner=mode_owner,
	N_QD=np.int64(N_QD),
	N_cavity=np.int64(N_cavity),

)

np.savez(
	"tc_params_AU.npz",
	cavity_loss_rates_au=cavity_loss_rates_au,
	ham_sys_AU=ham_sys_AU,
	w_AU=w_AU,
	Vklq_AU=Vklq_AU,
	mode_owner=mode_owner,
	N_QD=np.int64(N_QD),
	N_cavity=np.int64(N_cavity),
	nmode_per_qd=np.int64(nmode_per_qd),
	nstate_per_qd=np.int64(nstate_per_qd),
	ns=np.int64(ns),
	nw=np.int64(nw)
)

print("Saved tc_params_AU.npz")
print(f"QD_list = {QD_list}")
print(
	f"states = {ns} (QD states = {ns_qd}, N_QD={N_QD}, "
	f"nstate_per_qd={nstate_per_qd}, N_cavity={N_cavity})"
)
print(
	f"modes: nw={nw}, per-QD={nmode_per_qd_list}, "
	f"strong/bin via mode_select={mode_select}"
)

print("Cavity photon lifetime [fs]:", cavity_lifetime_fs)


