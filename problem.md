# Final Project: nonlinear parameter estimation

Math 589A, Fall 2026. Released **November 16**; due **December 11, 11:59 p.m.
Arizona time**. The project is **20% of the course grade**, split equally between
**Final Project Code** and **Final Project Report** in Gradescope. Each has
50 raw points. The separate two-hour Written Final is 20% of the course grade.
Expected additional effort after the homework: 18–24 hours. Work individually.

## Scientific question

How can a fit have a small residual while its physical parameters are inaccurate?
Investigate this using `m(t)=a*exp(-b*t)+c`, with a,b>0, and coordinates
`q=(log(a),log(b),c)`. The supplied model, Jacobian, data generator, baseline,
and plotting/HPC scripts give you a reproducible starting point.

The physical truth is (2,0.8,0.5), and the default starting parameters are
(1.5,0.6,0.4). The q-coordinate Jacobian row is

    (a*exp(-b*t), -a*b*t*exp(-b*t), 1).

For residual r(q)=m(q)-z, the objective is `0.5*r@r` and its gradient is J.T@r.
Do not confuse zero gradient of this objective with zero data residual.

## Begin on release day

1. Create/activate a Python environment and install `requirements.txt`.
2. Run `python scripts/reference_demo.py`. This supplied comparison runs before
   any student TODO is implemented. Inspect the exact calibration and the three
   noisy reference fits. It is not your submitted implementation.
3. Read `problem.md`, `project.py`, and `model.py`. Verify model derivatives
   with directional finite differences. Begin the mathematical interpretation.
4. Copy your corrected PA08 `broyden.py` and PA09 `bfgs.py` into the starter as
   you complete those homeworks. After November 30 the instructor will also
   release reference kernels; using them with attribution is permitted.
5. Check HPC access and prepare an environment now. The project uses independent
   fits, so a four-CPU batch allocation is sufficient for its parallel comparison.

## Required investigation

**Exact calibration.** Use three noiseless measurements at t=0,1,2 and Broyden
to solve the three residual equations. Initialize H0 by solving J(q0) H0=I.
Compare with the supplied Newton reference and equally spaced closed-form
calibration. Report residual, recovered physical parameters, and separate
function/Jacobian counts. These are square root-finding equations.

**Noisy fitting.** Fit 40 measurements using BFGS on the least-squares objective.
Compare with the library BFGS baseline. Report objective, gradient infinity norm,
residual norm, iterations, and evaluation counts. Retain failure statuses.
These overdetermined residual equations generally have no common zero.

**Conditioning.** Run `scripts/experiments.py`: T=0.2,1,4, seeds 589–592, standard
deviation 0.001, always with 40 samples in [0,T]. Report every core case in the
saved table; the report can summarize by interval. The supplied
`data/core-data.npz` stores these data as well as providing the generator.
Library SVD is permitted. For full-column-rank J, the linearized perturbation
relation is delta_q approximately J_pseudoinverse delta_z. Thus a small minimum
singular value permits large parameter sensitivity. The condition number alone
is a worst-case indicator, not the exact error for a particular noise sample.
Report condition numbers in q coordinates and parameter errors in physical
(a,b,c) coordinates, identifying this distinction.

**One extension.** Choose noise or initialization using
`python scripts/extension.py noise` or `... initialization`. Each supplies
12 cases at T=1 with the same four seeds. The noise levels are 1e-4,1e-3,1e-2;
the initial q offsets are (0,0,0), (0.1,-0.1,0.1), and (-0.1,0.1,-0.1).
Alternatively, investigate parameter scaling with a clearly stated change of
coordinates and correct chain rule, at most 12 cases. State one hypothesis,
present the evidence, and give a concise conclusion. Do exactly one extension.

**HPC.** Use `scripts/hpc_batch.sh` as a Slurm starting point, supplying the
allocation/partition your account requires. The fixed batch has 180 fits,
seeds 589+i, with T cycling through 0.2,1,4. Run 1,2,4 workers, three repetitions
each, with BLAS threads fixed to 1. Compare identical batches using
`scripts/compare_batches.py` before interpreting median runtimes and speedups.
Save the job script, scheduler log, metadata, and raw results. Time includes
process-pool startup and excludes imports; report that convention. Explain
overhead if parallelization is slower. No speedup threshold is graded. If HPC
access fails, document the failure and contact the instructor; local runs must
be labeled local and must not be presented as HPC evidence.

## Code contract and 50-point rubric

Implement these functions in `project.py`, using the existing solver interfaces.

| Function | Points | Required behavior |
| --- | ---: | --- |
| `fit_exact(t,z,q0)` | 15 | Initialize H0 from the supplied Jacobian; call Broyden with tol=1e-10, max_iter=100; return its result plus njev=1 |
| `fit_noisy(t,z,q0)` | 15 | Use BFGS on the supplied objective/gradient, tol=1e-8, max_iter=500; return the full PA09 result |
| `diagnostics(q,t,z,truth)` | 10 | Compute the independent quantities below from q, not from claimed solver metadata |
| `gradient_check(q,t,z,direction,steps)` | 5 | Normalize direction; return absolute errors between centered directional differences and analytic gradient dot direction, in input step order |
| `run_case(T,seed,sigma=.001,q0=None)` | 5 | Generate the 40-point data, fit from START by default, and return a complete reproducible record |

`diagnostics` returns `residual_norm` (2-norm), `objective`, `gradient_norm`
(infinity norm), `singular_values` (descending), `condition` (largest/smallest),
`parameter_error` (relative 2-norm error in physical coordinates), and
`prediction_error` (RMS difference from the noiseless truth on the input times).
The truth input is in q coordinates. `run_case` adds `T`, `seed`, `sigma`, `q`,
`status`, `converged`, `iterations`, `nfev`, and `ngev`. Preserve unconverged
cases; do not remove them or return a fabricated successful record.

Public checks: `make check`. Core study: `make experiments`. Package the code
using `make submission`. Upload **submission.zip alone**, containing
`project.py`, `broyden.py`, `bfgs.py`, and `AUTHORS.md`. The grader supplies
`model.py` and `support.py`; it does not read a free-form LaTeX report. The code
must not depend on network access, files outside the submission, or large data.
Library solvers are comparison tools; submitted fitting uses the specified
Broyden/BFGS kernels. After November 30, attributed instructor kernels are allowed.

Maintain your complete source, tests, small result tables, environment record,
and run instructions in your project repository. The Report submission may
include the repository URL and commit identifier as provenance; Gradescope is
the submission of record. Commit output tables, job script and log, and enough
information to reproduce the figures. Do not commit virtual environments or
unnecessary large artifacts.

## Report and 50-point rubric

Fill the supplied six-page fixed-layout report and retain its two continuation
pages. Insert plots/tables into the designated regions without moving them.
Do not insert earlier pages or place answers outside the boxes. If needed, mark
the relevant box and continue on an end page. Submit this PDF to **Final Project
Report**, separately from Code.

The report awards 25 points for mathematical interpretation and core numerical
evidence, 10 for the bounded extension, 10 for HPC evidence, and 5 for specific
verification of acknowledged AI-assisted work. If no AI was used, say so and
describe an independent check of your own work for the same 5 points. There is
no separate presentation or graded intermediate milestone.

Suggested rhythm: reference run and derivative checks November 16–20; homework
kernel integration by November 30; core study and extension December 1–4;
analysis, HPC evidence, and report December 5–11. There are no required
submissions December 1–10. Verify that both final Gradescope uploads are complete.
