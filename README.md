# MC-TIS

Code accompanying the manuscript *A surrogate-guided computational framework for selective multi-channel temporal interference stimulation of upper-limb peripheral nerves*.

The code designs current prescriptions for a fixed, two-ring array of 16 surface electrodes. It reconstructs electric fields and extracellular potentials along the median, ulnar and radial nerves, uses a surrogate activation index (SAI) with NSGA-II to select prescriptions, and evaluates them with the McIntyre–Richardson–Grill (MRG) axon model. The three outcomes are first target propagation, target bursting in all five stimulus cycles and first off-target propagation.

## Installation

The core package (field reconstruction, SAI and NSGA-II) requires Python 3.10 or later. For the full workflow including CPU MRG simulations, use Python 3.11 or later. Install the package from the repository root.

```sh
python -m pip install -e .
```

For MRG simulations, install NEURON 9.0.2 and PyFibers 0.11.0 in the same environment. Compile the mechanisms with `pyfibers_compile`, then run `mctis check-neuron`. [PyFibers 0.11.0 requirements](https://pypi.org/project/pyfibers/0.11.0/)

## Reuse a current prescription

P1–P5 are the five representative prescriptions from the median-nerve optimization in the Yoon-sun right arm. P3 is the knee point. Each JSON lists 16 contacts and two rows of signed peak currents in amperes at α = 1, ordered by carrier (2000 and 2025 Hz). [P1–P5 prescriptions](examples/yoonsun_median/)

Supply a compatible basis with the same electrode numbering and voltage reference. To build it from your own Sim4Life exports, run `mctis input-template manifest.json`. Fill in the 15 unit-voltage port solutions, reduced admittance matrix and three nerve paths (native curves and matching line exports), then run `mctis prepare manifest.json runs/basis`. All five prescriptions reuse this basis.

```sh
mctis thresholds runs/basis examples/yoonsun_median/P3.json runs/p3 --grid 0 4 8 12 16 20
```

Values passed to `--grid` are dimensionless amplitude scaling factors α. At α = 1, the positive-source peak currents sum to 2 mA across both carriers. Choose a grid suited to your model.

To design new prescriptions on your basis, run `mctis optimize runs/basis runs/search --target median`.
