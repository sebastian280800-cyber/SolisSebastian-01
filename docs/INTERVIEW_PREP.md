# Technical interview practice

A learning aid for discussing the portfolio's synthetic demonstrations. These answers describe the software, not personal claims of experience. Use only statements you can independently explain and substantiate.

## 1. Structural graph distance

**Question:** Why are Euclidean distance and network distance different?

Euclidean distance is physical separation. In these demonstrations, network distance is the minimum summed inverse-positive-edge-weight cost across paths. A long physical separation can still have low graph cost. Edge weights need a documented interpretation; inverse weight is a modeling choice, not a physical unit.

**Exercise:** In connectomics/demo.py, change a shortcut weight and predict the direction of the observed cost. Verify by rerunning the example.

**Question:** Why match for geometry?

Physical separation can confound graph-distance comparisons. A matched descriptive comparison asks whether the cost differs from candidate controls of similar physical separation. Report missing control matches and coverage rather than treating missing comparisons as evidence.

## 2. Diffusion reconstruction

**Question:** What do FA and MD measure?

FA quantifies anisotropy of tensor eigenvalues; MD is their mean. Neither is a specific histological marker. DTI represents a single principal tensor direction and is inadequate for crossing-fiber complexity.

**Question:** How is the adjacency matrix produced?

The educational tracker follows the principal tensor direction on a restricted aligned grid. Streamline endpoints are assigned to nonzero labels, inter-label counts are aggregated symmetrically, and unassigned or same-label tracks are reported. Counts are sensitive to reconstruction and seeding and do not represent axon counts.

**Exercise:** Run diffusion-mri/pipeline.py. Inspect qc.json, label_ids.csv and connectivity.csv. Explain why label order matters and why comparing raw streamline counts across acquisitions can be problematic.

## 3. Longitudinal masks

**Question:** How is new lesion territory defined?

The demonstration takes follow-up minus baseline mask and optionally restricts to voxels beyond a distance threshold from baseline. The thresholds are sensitivity definitions, not biological invasion margins. Registration and shared physical geometry are prerequisites.

**Question:** Is regional occupancy the same as disconnectivity?

No. Occupancy measures the fraction of selected voxels within atlas parcels. Disconnectivity estimates disruption of structural connections, typically using a different model and tract information. The public longitudinal demonstration uses occupancy and does not implement NeMo/ChaCo or the unpublished research pipeline.

**Exercise:** Run longitudinal-network/pipeline.py. Explain matched_target_mass, expected_minus_observed, and the distinction between an empty mask and no matched control.

## 4. Network null models

**Question:** What does fixed-support weight randomization preserve?

The example preserves binary edge support and the global distribution of positive weights, but not node strengths or spatial wiring constraints. Its upper-tail Monte Carlo p-value is specific to that null; it is not evidence for a clinical association or a degree-preserving rewiring test.

## 5. Reproducibility

**Question:** What does a passing GitHub Actions run establish?

The tested examples executed and the specified assertions held in the recorded software environments. It does not establish accuracy on external data, generalizability, clinical validity, or personal authorship.

## 6. Statistical modeling

Explain why log risk ratios are pooled on the log scale, why REML estimates between-study variance, what changes with modified Hartung-Knapp inference, and why small study counts and continuity corrections warrant caution. Inspect meta-analysis/meta.py rather than assuming it reproduces a specific manuscript.

## Mock interview checklist

- Demonstrate a project live from a clean environment.
- Predict the effect of an input change before running it.
- Describe a failed test and what it taught you.
- Explain physical versus graph units and disconnected nodes.
- Distinguish clinical research from synthetic examples.
- Identify AI-assisted portions and state your own contribution accurately.
- Discuss the original research code only where sharing is authorized.
