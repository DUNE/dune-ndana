# DUNE spine-reco-interaction-viewer

This package provides an event display for studying a single reconstructed
interaction identified at the CAF-level, reconstructed by **SPINE**, using the
SPINE HDF5 file directly (no CAF file needed).

> **Disclaimer:** the writing of this script was significantly accelerated
> with an AI coding assistant. In the interest of getting this out there for
> analysers, it has not been through review with a fine-tooth comb. It should
> be used for visual checks / debugging only, not for real analysis.

![Example of an event display](example_display.png)

Optionally, the ND-LAr module boundaries (v5.1 / `MiniProdN5p1` geometry) can
be overlaid on the 2D projection plots with `--show-module-boundaries`:

![Example of an event display with module boundaries](example_display_with_module_boundaries.png)

A suggested workflow:

- Create a list of reconstructed interactions (run number, spill ID
  (event index), and reconstructed interaction ID) that pass some CAF
  selection.
- Find the corresponding SPINE HDF5 file using the run number.
- For a given reconstructed interaction, pass the SPINE HDF5 file, the spill
  ID (event index), and the reconstructed interaction ID to this tool.
- Have fun debugging the interaction!

The best truth match (argmax interaction-level IoU) is always looked up and
drawn automatically; if the reco interaction has no truth match at all, a
reco-only display is produced.

The package can be installed with pip:
```
pip install spine-reco-interaction-viewer
```

The primary way to generate an event display is with the
`spine-reco-interaction-viewer` command which is a CLI that is included in
the pip installation. Alternatively, you can import the
`spine_reco_interaction_viewer.helpers` module in Python.

## Usage via `spine-reco-interaction-viewer` CLI

The basic usage of the CLI is:
```
spine-reco-interaction-viewer /path/to/SPINE.hdf5 <event_idx> <reco_id>
```
which saves a PNG of the event display, defaulting to
`event<event_idx>_reco<reco_id>.png` in the current directory. The full usage
can be seen with `spine-reco-interaction-viewer --help`:
```
usage: spine-reco-interaction-viewer [-h] [--out OUT] [--show-module-boundaries]
                                      hdf5_path event_idx reco_id

positional arguments:
  hdf5_path             Path to the SPINE HDF5 file
  event_idx             Event index (0-based)
  reco_id               Reco interaction id within that event

options:
  -h, --help            show this help message and exit
  --out OUT             Output PNG path. Defaults to
                        event<event_idx>_reco<reco_id>.png in the current
                        directory.
  --show-module-boundaries
                        Overlay ND-LAr module boundaries (dashed gray
                        rectangles) on the 2D projection plots. Geometry is
                        taken from SPINE's own nd-lar "mp5-1" (v5.1) detector
                        description
                        (https://github.com/DeepLearnPhysics/spine/blob/main/src/spine/geo/config/nd-lar/nd-lar_mp5-1_geometry.yaml),
                        matching the MiniProdN5p1 production (default: False).
```

## Usage via `spine_reco_interaction_viewer.helpers`

You may want to interact directly with functions written in the
`spine_reco_interaction_viewer.helpers` module, for example if you wanted to
write a script that produced a bunch of event displays for later viewing.

You can see an example of this in the `spine-reco-interaction-viewer` CLI
source [code](https://github.com/DUNE/dune-nd-ana/blob/develop/ndlar-spine-reco-interaction-viewer/src/spine_reco_interaction_viewer/cli.py).
