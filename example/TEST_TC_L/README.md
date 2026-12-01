# TEST_TC_1meV with cavity loss

`TC_parameters_mash.py` now saves `cavity_loss_rates_au` in
`tc_params_AU.npz`. The chosen photon **population** lifetime is 100 fs for
each of the three cavity modes, corresponding to approximately
`2.4188843266e-4` inverse atomic times. Regenerate the archive on the system
where your existing QD data are available:

```bash
python TC_parameters_mash.py
python ../../mash.py @tc_ext.in -ntraj 1280 -npar 1 -rho -ead -seed 713
```

Build the revised Fortran extension first. Full build instructions and
executable synthetic benchmarks are in
[`../../validation/README.md`](../../validation/README.md); mathematical
details are in [`../../docs/tc_lindblad_mash.tex`](../../docs/tc_lindblad_mash.tex).
The Fortran benchmarks must be run on a compatible build before production use.

State indices remain `0..11` for QDs and `12..14` for cavity modes. Ground
is the separate absorbing state at output/initialization index `15`.
The saved Hamiltonian and `ns=15` describe the excited mapping block; output
populations include a sixteenth, ground-state column. Loss is enabled only
for TC archives containing the new rate key. `-tc_loss_scale 0` recovers
coherent MASH with a zero ground column.

For an exact electronic comparison, preserve previous outputs, then run:

```bash
OMP_NUM_THREADS=1 python ../../mash.py @tc_ext.in \
  -init 12 -nucsamp clzero -tc_frozen -basis site \
  -ntraj 12800 -npar 128 -rho -seed 713
python ../../validation/compare_tc_reference.py --init 12
```

The new path is a signed spectral Lindblad--MASH extension. Read
`pop_stderr.out` and `tc_statistics.out` alongside `pop.out`; do not
renormalize by surviving trajectories or discard signed contributions.
