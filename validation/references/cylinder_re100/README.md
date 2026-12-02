# Circular cylinder at Re = 100: reference values

Laminar, two-dimensional, periodic vortex shedding behind a circular cylinder
in a uniform stream. Reynolds number 100 on the diameter D and the freestream
speed U; coefficients per D and unit span; Strouhal number St = f D / U.

| source | method | St | mean CD | CL amplitude |
|---|---|---|---|---|
| Park, Kwon and Choi, KSME Int. J. 12 (1998) 1200-1205, doi 10.1007/BF02942594 | incompressible Navier-Stokes, C-grid, far field at 50 D or more | 0.165 | 1.33 | 0.33 |
| Williamson, Annu. Rev. Fluid Mech. 28 (1996) 477-539 | experiments (parallel shedding) | 0.164 | | |

`reference.json` of the validation case judges against the first row.

**How the values were obtained.** They were not read from the papers
themselves, which were not at hand: they are the values these two sources
are credited with in the comparison tables of later papers, looked up on
2026-12-02:

- St 0.165, CD 1.33, CL' 0.33 for Park et al., and St 0.164 for Williamson,
  in the single-cylinder validation table (Re = 100) of
  <https://www.koreascience.or.kr/article/CFKO200719463977086.pdf>;
- CD 1.33 for Park et al. again in the Re = 100 comparison of
  <https://arxiv.org/abs/2205.15886>.

Check them against the original papers before quoting them elsewhere. The
tables give two or three significant figures; no value was converted.

**What CL' is.** The tables do not say whether CL' is the amplitude or the
root mean square of the lift. It is taken here as the amplitude (half the
peak-to-peak range): 0.33 is the amplitude other computations at Re = 100
report, and a root mean square of 0.33 would mean an amplitude of 0.47.

**What these values are not.** They are incompressible. The validation case
runs at Mach 0.2, where compressibility raises pressure loads by about
1 / sqrt(1 - M^2) - 1 = 2 %, so agreement closer than that is not expected.
They are not grid-converged to the digits given, and the far-field distance
and the blockage differ between sources: published computations at Re = 100
spread over about 0.164 to 0.166 in St, 1.32 to 1.35 in CD and 0.32 to 0.34 in
the lift amplitude.
