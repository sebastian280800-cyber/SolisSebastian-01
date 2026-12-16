# Structural Connectomics: Spatial Graphs and Lesion Overlap

Two small, executable Python demonstrations inspired by research questions in computational neuro-oncology and structural connectomics. **AI-assisted educational code; synthetic data only.** These are not the original research pipelines, validated clinical tools, or patient-level results.

## 1. Geometry-conditioned network distance

Question: can two regions at similar physical distances from a source differ in graph-based distance?

- Represent a structural network as a symmetric weighted adjacency matrix.
- Convert positive edge weights into costs using inverse weighting; zero indicates an absent edge.
- Calculate multi-source weighted shortest paths with Dijkstra's algorithm.
- Identify control nodes within an explicit Euclidean-distance tolerance, excluding source and target nodes.
- Report observed distance, mean matched-control distance, their difference, and match availability.

A positive expected-minus-observed value indicates a lower observed network cost relative to the matched toy controls. It is descriptive, not evidence of a clinical effect. The synthetic graph contains a deliberately inserted shortcut to make the distinction inspectable.

## 2. Lesion–streamline intersection

Question: how can a spatial lesion intersect connections in a reconstructed network?

- Represent streamlines as 3D polylines and a lesion as a sphere.
- Test every line segment against the sphere using closest-point geometry.
- Aggregate intersected and total streamline weights by undirected edge.
- Report weighted intersection fractions. A fraction is geometric overlap, not proof of biological disconnection or functional impairment.

## Extended projects

See [the extended suite](EXTENSIONS.md) for five additional demonstrations: alternate network reconstruction comparison, resection perturbation, longitudinal lesion evolution, spatial dose escape, and imaging grid quality control. It includes NumPy/SciPy dependencies and separate tests.

## Run locally

Python 3.10+; no third-party dependencies for the two original demonstrations. The extended suite requires NumPy and SciPy.

From the root of this repository:

```bash
cd connectomics
python3 demo.py --output outputs/demo.json
python3 -m unittest -v test_demo
```

Inspect the JSON output for per-target controls, expected and observed graph costs, and edge-level overlap fractions. Try changing the shortcut weight, tolerance, or sphere radius in synthetic_example() and rerun.

## Files

- demo.py — implementation, synthetic input generation, command-line entry point
- test_demo.py — known-answer tests for graph costs, disconnected graphs, matching, validation, and lesion overlap

## Research context and limits

A research-grade implementation would require appropriate spatial registration and quality control, tractography or validated normative connectivity data, explicit node mapping and edge definitions, sensitivity analyses, and proper statistical inference. This example does not implement MRI preprocessing, tractography reconstruction, clinical lesion segmentation, or patient-level hypothesis testing. It is not intended to reproduce unpublished analyses. No clinical data, institutional data, or manuscript-specific results are included.

The demonstration was developed with AI assistance; reviewers should evaluate the code and the applicant's understanding of the methods directly.
