# Industrial reverse-engineering validation route

## Scope

The target is a dimensionally verified CAD reconstruction, not a visually
plausible mesh. A claim of 2 mm accuracy requires traceable scale and an
independent reference measurement.

## Production route

1. Capture external surfaces with a calibrated structured-light scanner.
2. Measure datum planes, axes, mounting holes and inaccessible interfaces with
   CMM. Disassemble and rescan parts when internal geometry is required.
3. Use photographs and COLMAP/OpenMVS only to supplement appearance and visible
   surface coverage.
4. Register all measurements in the engineering A/B/C datum coordinate system.
5. Clean and segment point clouds with Open3D/PCL.
6. Fit analytic primitives and reconstruct an editable feature tree in
   NX/CATIA or OpenCascade. Keep the scan mesh as reference evidence.
7. Compare the reconstructed surface with the laser reference. Report
   bidirectional RMSE, P95, maximum deviation and coverage.
8. Inspect critical dimensions independently with CMM. Do not use best-fit ICP
   for datum, hole-position or axis-coaxiality acceptance.

## Current implementation

The remote server already has COLMAP and OpenMVS executables used by
`worker/mvs_pipeline.sh`. `worker/evaluate_scan.py` provides a separate
metrology gate for PLY point clouds in millimeters.

```powershell
python worker/evaluate_scan.py reference.ply candidate.ply `
  --threshold-mm 2 --voxel-mm 0.5 --output deviation-report.json
```

Pass requires all of:

- Bidirectional surface P95 no greater than 2 mm.
- At least 95% of reference points covered within 2 mm.
- At least 95% of candidate points within 2 mm of the reference.

## Public validation data

TIP3D is a CC BY 4.0 benchmark of real industrial parts with Keyence laser
ground truth.

- V1 contains 360-degree videos suitable for a COLMAP/OpenMVS experiment.
- V2 contains two calibrated camera images, four visible 25 mm ArUco markers
  and a ground-truth PLY. Two views are not sufficient for a reliable complete
  OpenMVS model, so V2 is used for scale and metric validation only.
- The publisher reports Keyence LJ-S160 repeatability of 5 micrometers in XY
  and 3 micrometers in Z.

Records:

- https://zenodo.org/records/20037904
- https://zenodo.org/records/22771386

This dataset covers millimeter-to-centimeter parts. Passing it does not prove
2 mm accuracy for an engine-sized assembly. A second acceptance set must be
captured with the actual scanner, fixture and CMM used in production.
