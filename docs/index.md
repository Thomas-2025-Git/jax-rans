# JAX-RANS

RANS solver in JAX: Euler, laminar Navier-Stokes and
Spalart-Allmaras RANS on structured grids, in 2D and 3D, on CPU or GPU (one
or several), with exact derivatives of the converged forces. Grids are automatically generated round a single airfoil and can be generated for multi-element airfoils using a template block structure. Alternatively it supports user input grids from Plot3D and CGNS files with any number of blocks. A
case is two JSON files.

Try a quickstart notebook simulating transonic airfoil and its derivatives in the browser:
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/giovannicatalani/jax-rans/blob/main/notebooks/quickstart.ipynb)

```bash
pip install jax-rans
jaxrans mesh my_case        # build and check the grid; writes grid.cgns
jaxrans run my_case         # solve; writes volume.cgns, surface.dat, history.csv, summary.json
jaxrans sweep my_case --alpha -2 10 1 --mach 0.70 0.75
```

**Start here**

1. [Setting up a case](case-setup.md): the two JSON files, the freestream in physical units.
2. [Running cases](guide.md): the three commands, what they print, sweeps, several GPUs.
3. [Outputs](outputs.md): the files, their variables, opening them in ParaView and Tecplot.
4. [Good practice](good-practice.md): grids, settings per flow type, judging convergence, troubleshooting.

**Geometry and grids**

- [Your own airfoil](own-airfoil.md)
- [A multi-element airfoil](multi-element.md)
- [A 3D wing](wing-3d.md)
- [A swept wing section (2.5D)](swept.md)
- [Boundary conditions](boundary-conditions.md)

**Reference**

- [Case reference](case_reference.md): every key, its default and meaning
- [Derivatives](gradients.md): dCL/dalpha and friends from a converged run
- [Equations and method](theory.md)
- [Install troubleshooting](install-troubleshooting.md)
- [Developer guide](developer.md) and [design notes](dev/notes.md)

Licensed under the GNU GPL v3.
