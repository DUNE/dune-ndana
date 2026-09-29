"""
ALEX B'S DISCLAIMER: The writing of this script was significantly accelerated
with Claude. In the interest of getting this out there for analysers, I have not
been through it with a fine-tooth comb. It should be used for visual checks / debugging
only, not for real analysis.

An event display for studying a reconstructed interaction identified at
the CAF-level, reconstructed by SPINE. A suggested workflow would be:

- Create a list of reconstructed interactions (run number, spill ID (event ID),
  and reconstructed interaction ID) that pass some CAF selection.
- Find the corresponding SPINE HDF5 files using the run number.
- For a given reconstructed interaction pass the spill ID (event_id),
  reconstructed interaction ID (reco_id) and SPINE file (hdf5_path) to this
  script.
- Have fun debugging the interaction!

The best truth match interaction (argmax interaction-level IoU) is always
drawn automatically; if the reco interaction has no truth match at all, a
reco-only display is produced.
"""

import argparse
import os

import matplotlib
matplotlib.use('Agg')

from spine_reco_interaction_viewer.helpers import make_display, best_truth_id


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('hdf5_path', help='Path to the SPINE HDF5 file')
    parser.add_argument('event_idx', type=int, help='Event index (0-based)')
    parser.add_argument('reco_id', type=int, help='Reco interaction id within that event')
    parser.add_argument('--out', default=None,
                         help='Output PNG path. Defaults to '
                              'event<event_idx>_reco<reco_id>.png '
                              'in the current directory.')
    parser.add_argument('--show-module-boundaries', action='store_true', default=False,
                         help='Overlay ND-LAr module boundaries (dashed gray '
                              'rectangles) on the 2D projection plots. '
                              'Geometry is taken from SPINE\'s own nd-lar '
                              '"mp5-1" (v5.1) detector description '
                              '(https://github.com/DeepLearnPhysics/spine/blob/main/'
                              'src/spine/geo/config/nd-lar/nd-lar_mp5-1_geometry.yaml), '
                              'matching the MiniProdN5p1 production (default: False).')
    args = parser.parse_args()

    if not os.path.isfile(args.hdf5_path):
        parser.error('no such file: %s' % args.hdf5_path)

    # Always draw the best (argmax IoU) truth match automatically.
    truth_id, iou = best_truth_id(args.event_idx, args.reco_id, args.hdf5_path)
    if truth_id is None:
        print('No truth match found for event %d, reco interaction %d '
              '-- producing a reco-only display.' % (args.event_idx, args.reco_id))
    else:
        print('Best truth match: truth interaction %d (IoU=%.3f)' % (truth_id, iou))

    if args.out is not None:
        outpath = args.out
    else:
        outpath = 'event%d_reco%d.png' % (args.event_idx, args.reco_id)

    make_display(event_idx=args.event_idx, reco_id=args.reco_id, truth_id=truth_id,
                 outpath=outpath, hdf5_path=args.hdf5_path,
                 show_module_boundaries=args.show_module_boundaries)


if __name__ == '__main__':
    main()
