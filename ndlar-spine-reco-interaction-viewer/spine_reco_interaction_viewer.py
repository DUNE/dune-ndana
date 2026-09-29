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

Usage:
    python3 spine_reco_interaction_viewer.py <hdf5_path> <event_idx> <reco_id> [--out OUTPATH]

Examples:
    python3 spine_reco_interaction_viewer.py my_file.hdf5 0 19
    python3 spine_reco_interaction_viewer.py my_file.hdf5 0 19 --out /tmp/display.png
"""

import argparse
import os
import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
from matplotlib.colors import to_rgb

TRUE_COLOR = 'tab:blue'
RECO_COLOR = 'tab:red'
OVERLAP_COLOR = 'tab:purple'
PDG_NAMES = {13: 'mu-', -13: 'mu+', 11: 'e-', -11: 'e+', 22: 'gamma', 2212: 'p', 211: 'pi+', -211: 'pi-'}
# SPINE's ParticleShape enum (src/spine/constants/enums.py):
# UNKNOWN=-1, SHOWER=0, TRACK=1, MICHEL=2, DELTA=3, LOWE=4, GHOST=5, LARCV_UNKNOWN=6
SHAPE_NAMES = {0: 'shower', 1: 'track', 2: 'michel', 3: 'delta', 4: 'lowe', 5: 'ghost', 6: 'larcv_unknown'}

# Neutrino flavor names, keyed by pdg_code (truth_interactions field)
NU_PDG_NAMES = {12: 'nu_e', -12: 'nu_e_bar', 14: 'nu_mu', -14: 'nu_mu_bar',
                16: 'nu_tau', -16: 'nu_tau_bar'}
# current_type: SPINE's NuCurrentType enum (0=CC, 1=NC)
CURRENT_TYPE_NAMES = {0: 'CC', 1: 'NC'}
# interaction_mode/interaction_type: GENIE's EScatteringType convention
# (source: DeepLearnPhysics/spine, src/spine/constants/enums.py, GenieNuInteractionType)
GENIE_INTERACTION_NAMES = {
    0: 'NULL', 1: 'QE', 2: 'SingleKaon', 3: 'DIS', 4: 'RES', 5: 'COH',
    6: 'Diffractive', 7: 'NuElectronElastic', 8: 'InverseMuDecay',
    9: 'AMnuGamma', 10: 'MEC', 11: 'CohElastic', 12: 'InverseBetaDecay',
    13: 'GlashowResonance', 14: 'IMDAnnihilation', 15: 'PhotonCoherent',
    16: 'PhotonResonance', 17: 'SinglePion',
}


def interaction_summary_line(true_ixn):
    """Human-readable 'nu_mu CC DIS (E_nu = 6.1 GeV)' summary line from a
    truth_interactions row."""
    nu_name = NU_PDG_NAMES.get(int(true_ixn['pdg_code']), str(true_ixn['pdg_code']))
    cur_name = CURRENT_TYPE_NAMES.get(int(true_ixn['current_type']), '?')
    mode_name = GENIE_INTERACTION_NAMES.get(int(true_ixn['interaction_mode']), str(true_ixn['interaction_mode']))
    e_nu_gev = float(true_ixn['energy_init']) / 1000.0
    return '%s %s %s   (E_nu = %.2f GeV)' % (nu_name, cur_name, mode_name, e_nu_gev)


# ND-LAr TPC/module geometry, used only to optionally overlay module
# boundaries on the 2D projection plots. Taken directly from SPINE's own
# geometry description of the detector (source:
# DeepLearnPhysics/spine, src/spine/geo/config/nd-lar/nd-lar_mp5-1_geometry.yaml,
# tag 'mp5-1' / version 5.1, matching the MiniProdN5p1 production). Each TPC's
# box is (position +/- dimensions/2); each module's box is the union of its
# (usually 2) TPCs, following the same logic as SPINE's own
# TPCChamber/TPCModule classes (src/spine/geo/detector/tpc.py).
_TPC_DIMENSIONS = np.array([46.788, 297.6, 95.232])  # (dx, dy, dz), cm
_TPC_MODULE_IDS = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10,
    11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 18, 18, 19, 19, 20, 20,
    21, 21, 22, 22, 23, 23, 24, 24, 25, 25, 26, 26, 27, 27, 28, 28, 29, 29, 30, 30,
    31, 31, 32, 32, 33, 33, 34, 34]
_TPC_POSITIONS = np.array([
    [-276.2885, -66.8713, 465.7559], [-323.7115, -66.8713, 465.7559],
    [-276.2885, -66.8713, 565.7559], [-323.7115, -66.8713, 565.7559],
    [-276.2885, -66.8713, 665.7559], [-323.7115, -66.8713, 665.7559],
    [-276.2885, -66.8713, 765.7559], [-323.7115, -66.8713, 765.7559],
    [-276.2885, -66.8713, 865.7559], [-323.7115, -66.8713, 865.7559],
    [-176.2885, -66.8713, 465.7559], [-223.7115, -66.8713, 465.7559],
    [-176.2885, -66.8713, 565.7559], [-223.7115, -66.8713, 565.7559],
    [-176.2885, -66.8713, 665.7559], [-223.7115, -66.8713, 665.7559],
    [-176.2885, -66.8713, 765.7559], [-223.7115, -66.8713, 765.7559],
    [-176.2885, -66.8713, 865.7559], [-223.7115, -66.8713, 865.7559],
    [-76.2885, -66.8713, 465.7559], [-123.7115, -66.8713, 465.7559],
    [-76.2885, -66.8713, 565.7559], [-123.7115, -66.8713, 565.7559],
    [-76.2885, -66.8713, 665.7559], [-123.7115, -66.8713, 665.7559],
    [-76.2885, -66.8713, 765.7559], [-123.7115, -66.8713, 765.7559],
    [-76.2885, -66.8713, 865.7559], [-123.7115, -66.8713, 865.7559],
    [23.7115, -66.8713, 465.7559], [-23.7115, -66.8713, 465.7559],
    [23.7115, -66.8713, 565.7559], [-23.7115, -66.8713, 565.7559],
    [23.7115, -66.8713, 665.7559], [-23.7115, -66.8713, 665.7559],
    [23.7115, -66.8713, 765.7559], [-23.7115, -66.8713, 765.7559],
    [23.7115, -66.8713, 865.7559], [-23.7115, -66.8713, 865.7559],
    [123.7115, -66.8713, 465.7559], [76.2885, -66.8713, 465.7559],
    [123.7115, -66.8713, 565.7559], [76.2885, -66.8713, 565.7559],
    [123.7115, -66.8713, 665.7559], [76.2885, -66.8713, 665.7559],
    [123.7115, -66.8713, 765.7559], [76.2885, -66.8713, 765.7559],
    [123.7115, -66.8713, 865.7559], [76.2885, -66.8713, 865.7559],
    [223.7115, -66.8713, 465.7559], [176.2885, -66.8713, 465.7559],
    [223.7115, -66.8713, 565.7559], [176.2885, -66.8713, 565.7559],
    [223.7115, -66.8713, 665.7559], [176.2885, -66.8713, 665.7559],
    [223.7115, -66.8713, 765.7559], [176.2885, -66.8713, 765.7559],
    [223.7115, -66.8713, 865.7559], [176.2885, -66.8713, 865.7559],
    [323.7115, -66.8713, 465.7559], [276.2885, -66.8713, 465.7559],
    [323.7115, -66.8713, 565.7559], [276.2885, -66.8713, 565.7559],
    [323.7115, -66.8713, 665.7559], [276.2885, -66.8713, 665.7559],
    [323.7115, -66.8713, 765.7559], [276.2885, -66.8713, 765.7559],
    [323.7115, -66.8713, 865.7559], [276.2885, -66.8713, 865.7559],
])


def _compute_module_boundaries():
    """Return a (35, 3, 2) array of [lower, upper] boundaries per axis (x, y,
    z), one per ND-LAr module, built from the TPC positions/dimensions above."""
    half = _TPC_DIMENSIONS / 2
    tpc_lower = _TPC_POSITIONS - half
    tpc_upper = _TPC_POSITIONS + half
    module_ids = np.asarray(_TPC_MODULE_IDS)
    boundaries = []
    for m in np.unique(module_ids):
        idx = np.where(module_ids == m)[0]
        lower = tpc_lower[idx].min(axis=0)
        upper = tpc_upper[idx].max(axis=0)
        boundaries.append(np.stack([lower, upper], axis=1))
    return np.stack(boundaries, axis=0)


MODULE_BOUNDARIES = _compute_module_boundaries()  # (35, 3, 2): [module, axis, lo/hi]


def draw_module_boundaries(ax, i1, i2):
    """Overlay a dashed rectangle outline for every ND-LAr module boundary
    on a 2D projection axis showing coordinate indices (i1, i2) of (x, y, z)."""
    for mod in MODULE_BOUNDARIES:
        lo1, hi1 = mod[i1]
        lo2, hi2 = mod[i2]
        ax.add_patch(mpatches.Rectangle((lo1, lo2), hi1 - lo1, hi2 - lo2,
                                         fill=False, edgecolor='gray',
                                         linestyle='--', linewidth=0.6, zorder=1))



def padded_lim(lo, hi, span):
    """Symmetric [lo,hi] window of total width `span`, centered on (lo+hi)/2."""
    mid = (lo + hi) / 2
    return (mid - span / 2, mid + span / 2)


def activity_range(points, axis_idx, margin_frac=0.2, min_margin=5.0):
    lo, hi = points[:, axis_idx].min(), points[:, axis_idx].max()
    pad = max((hi - lo) * margin_frac, min_margin)
    return lo - pad, hi + pad


def shared_square_extent(points_list, axis_indices, margin_frac=0.2, min_margin=5.0):
    """Given point clouds and a set of axis indices, return (lims_per_axis, D)
    such that every axis gets the SAME window width D, sized to fit the widest
    of the individual activity ranges. Used so that panels sharing an axis
    (e.g. z-x and z-y both showing z) end up the same physical size."""
    combined = np.vstack(points_list)
    ranges = {ax: activity_range(combined, ax, margin_frac, min_margin) for ax in axis_indices}
    D = max(hi - lo for lo, hi in ranges.values())
    lims = {ax: padded_lim(lo, hi, D) for ax, (lo, hi) in ranges.items()}
    return lims, D


def particle_summary_lines(particles, pdg_key='pdg_code', match_label='truth'):
    lines = []
    for p in particles:
        name = PDG_NAMES.get(int(p[pdg_key]), str(p[pdg_key]))
        shape = SHAPE_NAMES.get(int(p['shape']), str(p['shape']))
        role = 'primary' if p['is_primary'] else 'secondary'
        if len(p['match_ids']) == 0:
            match_str = 'no particle-level match'
        else:
            pairs = ', '.join('%s %d (IoU=%.3f)' % (match_label, mid, ov)
                               for mid, ov in zip(p['match_ids'], p['match_overlaps']))
            match_str = 'matched -> ' + pairs
        lines.append('id=%d  %-5s  %-7s  %-9s  %d vox   %s'
                      % (p['id'], name, shape, role, len(p['index']), match_str))
    return lines


def best_truth_id(event_idx, reco_id, hdf5_path):
    """Return (truth_id, iou) for the best (argmax IoU) interaction-level
    truth match of the given reco interaction, or (None, 0.0) if unmatched."""
    with h5py.File(hdf5_path, 'r') as f:
        ev = f['events'][event_idx]
        ri = f['reco_interactions'][ev['reco_interactions']]
        row = ri[ri['id'] == reco_id][0]
        mids, movl = row['match_ids'], row['match_overlaps']
        if len(mids) == 0:
            return None, 0.0
        k = int(np.argmax(movl))
        return int(mids[k]), float(movl[k])


def make_display(event_idx, reco_id, truth_id, outpath, hdf5_path, title_extra='',
                  show_module_boundaries=False):
    """If truth_id is None, only the RECO interaction is plotted/listed (no
    truth information at all) -- used for reco interactions with no
    particle-level or interaction-level truth match."""
    f = h5py.File(hdf5_path, 'r')
    ev_row = f['events'][event_idx]
    pts = f['points'][ev_row['points']]
    rparts = f['reco_particles'][ev_row['reco_particles']]
    tparts = f['truth_particles'][ev_row['truth_particles']]
    rixns = f['reco_interactions'][ev_row['reco_interactions']]
    tixns = f['truth_interactions'][ev_row['truth_interactions']]
    meta = f['meta'][ev_row['meta']][0]
    lower, upper = meta['lower'], meta['upper']  # (x, y, z) order

    r_this = [r for r in rparts if r['interaction_id'] == reco_id]
    reco_ixn = next(r for r in rixns if r['id'] == reco_id)
    reco_vtx = reco_ixn['vertex']
    reco_pts_all = np.vstack([pts[r['index']] for r in r_this])

    if truth_id is None:
        t_this = []
        true_vtx = None
        true_pts_all = np.empty((0, 3))
        iou = 0.0
    else:
        t_this = [t for t in tparts if t['interaction_id'] == truth_id]
        true_ixn = next(t for t in tixns if t['id'] == truth_id)
        true_vtx = true_ixn['vertex']
        true_pts_all = np.vstack([pts[t['index']] for t in t_this])
        iou = 0.0
        for mid, ov in zip(reco_ixn['match_ids'], reco_ixn['match_overlaps']):
            if mid == truth_id:
                iou = ov
                break

    x_rng = upper[0] - lower[0]
    y_rng = upper[1] - lower[1]
    z_rng = upper[2] - lower[2]

    # --- Row 1 (full detector volume): legend, 3D view, x-y (square) ---
    S = 0.00806  # inches per cm, chosen so the full-detector square cell is ~6in
    D_full = x_rng  # largest of the three physical ranges
    cell = D_full * S
    x_lim, _ = padded_lim(lower[0], upper[0], D_full), None
    y_lim = padded_lim(lower[1], upper[1], D_full)
    z_lim = padded_lim(lower[2], upper[2], D_full)

    legend_w = 7.2
    ml, mr, mb, mt, gap = 0.5, 0.4, 0.6, 0.9, 0.6
    row1_w = legend_w + gap + cell + gap + cell
    FW = ml + row1_w + mr

    # --- Row 2 (zoomed on activity): z-x, z-y, sized to fill the same FW ---
    zoom_pts = [reco_pts_all] if len(true_pts_all) == 0 else [true_pts_all, reco_pts_all]
    zoom_lims, _ = shared_square_extent(zoom_pts, axis_indices=(0, 1, 2))
    x_lim_zoom, y_lim_zoom, z_lim_zoom = zoom_lims[0], zoom_lims[1], zoom_lims[2]
    cell2 = (FW - ml - mr - gap) / 2

    FH = mb + cell2 + gap + cell + mt
    row2_y0 = mb
    row1_y0 = mb + cell2 + gap

    def rect(x0, y0, w, h):
        return [x0 / FW, y0 / FH, w / FW, h / FH]

    fig = plt.figure(figsize=(FW, FH))

    # --- Row 1, panel 1: legend with particle/vertex summaries ---
    ax_leg = fig.add_axes(rect(ml, row1_y0, legend_w, cell))
    ax_leg.axis('off')
    lines = []
    lines.append('RECO vertex: (%.1f, %.1f, %.1f) cm' % tuple(reco_vtx))
    if true_vtx is not None:
        lines.append('TRUE vertex: (%.1f, %.1f, %.1f) cm' % tuple(true_vtx))
        lines.append('TRUE interaction: ' + interaction_summary_line(true_ixn))
    else:
        lines.append('TRUE vertex: N/A (no truth match)')
    lines.append('')
    lines.append('RECO particles (interaction %d):' % reco_id)
    lines.extend('  ' + l for l in particle_summary_lines(r_this, match_label='truth'))
    lines.append('')
    if truth_id is not None:
        lines.append('TRUE particles (interaction %d):' % truth_id)
        lines.extend('  ' + l for l in particle_summary_lines(t_this, match_label='reco'))
    else:
        lines.append('TRUE particles: none (no truth match)')
    lines.append('')
    if truth_id is not None:
        primaries = [t for t in t_this if t['is_primary']]
        lines.append('TRUE primary trajectories (interaction %d):' % truth_id)
        if len(primaries) == 0:
            lines.append('  none found')
        else:
            for p in primaries:
                name = PDG_NAMES.get(int(p['pdg_code']), str(p['pdg_code']))
                lines.append('  G4ID=%d  %s' % (int(p['track_id']), name))
    else:
        lines.append('TRUE primary trajectories: none (no truth match)')
    ax_leg.text(0.0, 0.98, '\n'.join(lines), transform=ax_leg.transAxes,
                fontsize=8, family='monospace', va='top', ha='left')

    handles = [
        mlines.Line2D([], [], color=TRUE_COLOR, marker='s', linestyle='None', markersize=10, label='TRUE only'),
        mlines.Line2D([], [], color=RECO_COLOR, marker='s', linestyle='None', markersize=10, label='RECO only'),
        mlines.Line2D([], [], color=OVERLAP_COLOR, marker='s', linestyle='None', markersize=10, label='TRUE & RECO overlap'),
        mlines.Line2D([], [], color='red', marker='*', linestyle='None', markersize=14,
                       label='reco vertex (%.1f, %.1f, %.1f)' % tuple(reco_vtx)),
    ]
    if true_vtx is not None:
        handles.insert(3, mlines.Line2D([], [], color='black', marker='*', linestyle='None', markersize=14,
                                          label='true vertex (%.1f, %.1f, %.1f)' % tuple(true_vtx)))
    ax_leg.legend(handles=handles, loc='lower left', frameon=False, fontsize=8, bbox_to_anchor=(0.0, 0.0))

    # --- Row 1, panel 2: 3D view (full detector volume) ---
    ax3d = fig.add_axes(rect(ml + legend_w + gap, row1_y0, cell, cell), projection='3d')
    for t in t_this:
        xyz = pts[t['index']]
        ax3d.scatter(xyz[:, 2], xyz[:, 0], xyz[:, 1], s=10, marker='o', alpha=0.5, color='green', edgecolors='none')
    for r in r_this:
        xyz = pts[r['index']]
        ax3d.scatter(xyz[:, 2], xyz[:, 0], xyz[:, 1], s=10, marker='o', alpha=0.5, color='green', edgecolors='none')
    ax3d.set_xlabel('z [cm]'); ax3d.set_ylabel('x [cm]'); ax3d.set_zlabel('y [cm]')
    ax3d.set_xlim(lower[2], upper[2]); ax3d.set_ylim(lower[0], upper[0]); ax3d.set_zlim(lower[1], upper[1])
    ax3d.set_box_aspect((z_rng, x_rng, y_rng))
    ax3d.view_init(elev=3, azim=-89.9)
    ax3d.set_title('3D view (full detector volume)')

    def plot_2d(ax, i1, i2, xlabel, ylabel, xlim, ylim, title, bins=500):
        edges1 = np.linspace(xlim[0], xlim[1], bins + 1)
        edges2 = np.linspace(ylim[0], ylim[1], bins + 1)
        Hr, _, _ = np.histogram2d(reco_pts_all[:, i1], reco_pts_all[:, i2], bins=[edges1, edges2])
        Rm = Hr.T > 0
        img = np.ones((bins, bins, 3))
        if len(true_pts_all) > 0:
            Ht, _, _ = np.histogram2d(true_pts_all[:, i1], true_pts_all[:, i2], bins=[edges1, edges2])
            Tm = Ht.T > 0
            img[Tm & ~Rm] = to_rgb(TRUE_COLOR)
            img[Tm & Rm] = to_rgb(OVERLAP_COLOR)
        img[Rm & (img[..., 0] == 1) & (img[..., 1] == 1) & (img[..., 2] == 1)] = to_rgb(RECO_COLOR)
        ax.imshow(img, origin='lower', extent=[xlim[0], xlim[1], ylim[0], ylim[1]], interpolation='nearest')
        if true_vtx is not None:
            ax.scatter(true_vtx[i1], true_vtx[i2], marker='*', s=300, color='black')
        ax.scatter(reco_vtx[i1], reco_vtx[i2], marker='*', s=300, color='red')
        ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
        ax.set_xlim(*xlim); ax.set_ylim(*ylim)
        ax.set_title(title)
        ax.set_aspect('equal', adjustable='box')
        if show_module_boundaries:
            draw_module_boundaries(ax, i1, i2)

    # --- Row 1, panel 3: x-y (beam view), full detector volume, square ---
    ax_xy = fig.add_axes(rect(ml + legend_w + gap + cell + gap, row1_y0, cell, cell))
    plot_2d(ax_xy, 0, 1, 'x [cm]', 'y [cm]', x_lim, y_lim, 'x-y projection (beam view, full volume)')

    # --- Row 2, panel 1: z-x (top view), zoomed on activity, same size as z-y ---
    ax_zx = fig.add_axes(rect(ml, row2_y0, cell2, cell2))
    plot_2d(ax_zx, 2, 0, 'z [cm]', 'x [cm]', z_lim_zoom, x_lim_zoom, 'z-x projection (top view, zoomed)')

    # --- Row 2, panel 2: z-y (side view), zoomed on activity, same size as z-x ---
    ax_zy = fig.add_axes(rect(ml + cell2 + gap, row2_y0, cell2, cell2))
    plot_2d(ax_zy, 2, 1, 'z [cm]', 'y [cm]', z_lim_zoom, y_lim_zoom, 'z-y projection (side view, zoomed)')

    if truth_id is not None:
        fig.suptitle('Event %d: TRUE interaction %d vs RECO interaction %d (IoU=%.3f)%s'
                     % (event_idx, truth_id, reco_id, iou, title_extra), fontsize=14)
    else:
        fig.suptitle('Event %d: RECO interaction %d (no truth match)%s'
                     % (event_idx, reco_id, title_extra), fontsize=14)
    plt.savefig(outpath, dpi=150)
    plt.close(fig)
    f.close()
    print('saved to', outpath)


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
