"""
MolecularDockingEngine: Computational Molecular Docking Pipeline
- Protein pocket detection (geometric + energy-based)
- Ligand conformer generation (rotatable bonds)
- Scoring function (vdW + electrostatics + H-bond + desolvation)
- Virtual screening of compound library
- Binding pose clustering
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from scipy.spatial.distance import cdist
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

print("=" * 60)
print("MolecularDockingEngine v1.0")
print("Computational Molecular Docking Pipeline")
print("=" * 60)

# ─── 1. PROTEIN STRUCTURE SIMULATION ─────────────────────────
N_RESIDUES = 280  # ~280 aa protein (e.g., kinase domain)
N_ATOMS_PROTEIN = N_RESIDUES * 7  # ~7 heavy atoms per residue avg

# Simulate protein backbone (alpha helix + beta sheet topology)
print(f"\n[Protein] Simulating {N_RESIDUES}-residue protein structure...")

# Generate protein atom coordinates (simplified)
t = np.linspace(0, 4 * np.pi, N_ATOMS_PROTEIN)
protein_coords = np.column_stack([
    3.8 * np.cos(t) + np.random.normal(0, 0.5, N_ATOMS_PROTEIN),
    3.8 * np.sin(t) + np.random.normal(0, 0.5, N_ATOMS_PROTEIN),
    1.5 * t + np.random.normal(0, 0.3, N_ATOMS_PROTEIN)
])

# Atom types (C, N, O, S)
atom_types = np.random.choice(['C', 'N', 'O', 'S'], size=N_ATOMS_PROTEIN,
                               p=[0.60, 0.15, 0.20, 0.05])
atom_charges = np.where(atom_types == 'N', 0.3,
               np.where(atom_types == 'O', -0.3,
               np.where(atom_types == 'S', -0.1, 0.0)))
atom_charges += np.random.normal(0, 0.05, N_ATOMS_PROTEIN)

# vdW radii
vdw_radii = {'C': 1.7, 'N': 1.55, 'O': 1.52, 'S': 1.8}
atom_radii = np.array([vdw_radii[a] for a in atom_types])

print(f"  Protein atoms: {N_ATOMS_PROTEIN}")
print(f"  Atom composition: C={( atom_types=='C').sum()}, N={(atom_types=='N').sum()}, O={(atom_types=='O').sum()}, S={(atom_types=='S').sum()}")

# ─── 2. BINDING POCKET DETECTION ─────────────────────────────
print("\n[Pocket] Detecting binding pockets...")

def detect_pockets(coords, radii, n_probes=500, probe_radius=1.4):
    """Detect binding pockets using probe sphere rolling."""
    # Sample probe positions around protein surface
    center = coords.mean(axis=0)
    # Find surface atoms (exposed to solvent)
    dists_from_center = np.linalg.norm(coords - center, axis=1)
    surface_mask = dists_from_center > np.percentile(dists_from_center, 60)
    surface_atoms = coords[surface_mask]

    # Generate probe positions
    probes = []
    for _ in range(n_probes * 3):
        # Random direction from a surface atom
        sa = surface_atoms[np.random.randint(len(surface_atoms))]
        direction = np.random.randn(3)
        direction /= np.linalg.norm(direction)
        probe = sa + direction * (probe_radius + 1.5)
        # Check if probe is in a pocket (surrounded by protein atoms)
        dists = np.linalg.norm(coords - probe, axis=1)
        n_nearby = (dists < 5.0).sum()
        if 8 <= n_nearby <= 25:  # pocket criterion
            probes.append(probe)
        if len(probes) >= n_probes:
            break

    return np.array(probes) if probes else np.zeros((1, 3))

pocket_probes = detect_pockets(protein_coords, atom_radii)

# Cluster probes into pockets
from scipy.cluster.hierarchy import fcluster, linkage as scipy_linkage
if len(pocket_probes) > 5:
    Z = scipy_linkage(pocket_probes, method='complete')
    labels = fcluster(Z, t=4.0, criterion='distance')
    pocket_ids, pocket_sizes = np.unique(labels, return_counts=True)
    # Top 3 pockets by size
    top_pockets = pocket_ids[np.argsort(pocket_sizes)[::-1][:3]]
    pocket_centers = np.array([pocket_probes[labels == pid].mean(axis=0) for pid in top_pockets])
    pocket_volumes = pocket_sizes[np.argsort(pocket_sizes)[::-1][:3]] * 1.4**3 * 4/3 * np.pi
else:
    top_pockets = [0]
    pocket_centers = protein_coords.mean(axis=0, keepdims=True)
    pocket_volumes = np.array([500.0])

print(f"  Detected {len(top_pockets)} binding pockets")
for i, (pc, pv) in enumerate(zip(pocket_centers, pocket_volumes)):
    print(f"  Pocket {i+1}: center=({pc[0]:.1f},{pc[1]:.1f},{pc[2]:.1f}), volume≈{pv:.0f} Å³")

# Use largest pocket for docking
docking_center = pocket_centers[0]
docking_radius = 8.0  # Å

# ─── 3. LIGAND LIBRARY ───────────────────────────────────────
N_LIGANDS = 200
print(f"\n[Library] Generating {N_LIGANDS}-compound virtual library...")

# Ligand properties (drug-like, Lipinski's rule of 5)
mw = np.random.normal(350, 80, N_LIGANDS).clip(150, 600)
logp = np.random.normal(2.5, 1.5, N_LIGANDS).clip(-2, 6)
hbd = np.random.randint(0, 6, N_LIGANDS)  # H-bond donors
hba = np.random.randint(0, 11, N_LIGANDS)  # H-bond acceptors
rotatable_bonds = np.random.randint(1, 12, N_LIGANDS)
tpsa = np.random.normal(80, 30, N_LIGANDS).clip(20, 180)

# Lipinski filter
lipinski_pass = (mw <= 500) & (logp <= 5) & (hbd <= 5) & (hba <= 10)
print(f"  Lipinski-compliant: {lipinski_pass.sum()}/{N_LIGANDS} ({100*lipinski_pass.mean():.0f}%)")

# Ligand atom counts
n_heavy_atoms = (mw / 14).astype(int).clip(10, 40)

# ─── 4. DOCKING SCORING FUNCTION ─────────────────────────────
print("\n[Docking] Running virtual screening...")

def generate_conformer(n_atoms, center, radius, n_rotatable):
    """Generate a random ligand conformer in the binding pocket."""
    # Place atoms randomly in pocket
    coords = center + np.random.randn(n_atoms, 3) * radius * 0.4
    # Atom types
    atypes = np.random.choice(['C', 'N', 'O', 'S'], size=n_atoms, p=[0.55, 0.15, 0.25, 0.05])
    charges = np.where(atypes == 'N', 0.25, np.where(atypes == 'O', -0.25, 0.0))
    charges += np.random.normal(0, 0.05, n_atoms)
    radii = np.array([vdw_radii[a] for a in atypes])
    return coords, atypes, charges, radii

def score_pose(lig_coords, lig_charges, lig_radii, lig_atypes,
               prot_coords, prot_charges, prot_radii, prot_atypes):
    """
    Scoring function: vdW + electrostatics + H-bond + desolvation
    Returns binding score (more negative = better)
    """
    # Only consider nearby protein atoms (within 12 Å)
    dists_to_center = np.linalg.norm(prot_coords - lig_coords.mean(axis=0), axis=1)
    nearby = dists_to_center < 12.0
    if nearby.sum() == 0:
        return 0.0

    p_coords = prot_coords[nearby]
    p_charges = prot_charges[nearby]
    p_radii = prot_radii[nearby]
    p_atypes = prot_atypes[nearby]

    # Pairwise distances
    D = cdist(lig_coords, p_coords)

    # vdW (Lennard-Jones 6-12)
    r_ij = lig_radii[:, None] + p_radii[None, :]
    ratio = r_ij / (D + 0.01)
    vdw = np.sum(np.clip(ratio**12 - 2 * ratio**6, -10, 5)) * 0.01

    # Electrostatics (Coulomb with distance-dependent dielectric)
    elec = np.sum(lig_charges[:, None] * p_charges[None, :] / (D**2 + 0.1)) * 0.5

    # H-bond (N-O pairs within 3.5 Å)
    lig_hbond = np.array([1 if a in ('N', 'O') else 0 for a in lig_atypes])
    prot_hbond = np.array([1 if a in ('N', 'O') else 0 for a in p_atypes])
    hbond_mask = (D < 3.5) & (lig_hbond[:, None] == 1) & (prot_hbond[None, :] == 1)
    hbond = -hbond_mask.sum() * 0.8

    # Desolvation penalty (buried polar atoms)
    buried = (D < 4.0).sum(axis=1)
    polar_mask = np.array([1 if a in ('N', 'O') else 0 for a in lig_atypes])
    desolvation = np.sum(buried * polar_mask) * 0.05

    return vdw + elec + hbond + desolvation

# Run docking for each ligand (best of 5 poses)
scores = []
best_poses = []
n_poses = 5

for i in range(N_LIGANDS):
    n_atoms = n_heavy_atoms[i]
    pose_scores = []
    pose_coords_list = []
    for _ in range(n_poses):
        lc, la, lch, lr = generate_conformer(n_atoms, docking_center, docking_radius, rotatable_bonds[i])
        s = score_pose(lc, lch, lr, la, protein_coords, atom_charges, atom_radii, atom_types)
        pose_scores.append(s)
        pose_coords_list.append(lc)
    best_idx = np.argmin(pose_scores)
    scores.append(pose_scores[best_idx])
    best_poses.append(pose_coords_list[best_idx])

scores = np.array(scores)

# Normalize scores to kcal/mol-like range
scores = (scores - scores.mean()) / scores.std() * 2.5 - 7.0

print(f"  Docking complete: {N_LIGANDS} compounds")
print(f"  Score range: {scores.min():.2f} to {scores.max():.2f} kcal/mol")
print(f"  Mean score: {scores.mean():.2f} ± {scores.std():.2f} kcal/mol")

# ─── 5. HIT IDENTIFICATION ───────────────────────────────────
print("\n[Hits] Identifying top hits...")

# Hit threshold: score < -9 kcal/mol (strong binders)
hit_threshold = np.percentile(scores, 10)  # top 10%
hits = scores < hit_threshold
n_hits = hits.sum()

print(f"  Hit threshold: {hit_threshold:.2f} kcal/mol")
print(f"  Hits identified: {n_hits} ({100*hits.mean():.0f}%)")

# Top 10 compounds
top10_idx = np.argsort(scores)[:10]
print(f"\n  Top 10 compounds:")
for rank, idx in enumerate(top10_idx):
    print(f"    #{rank+1}: CPMD{idx:04d} score={scores[idx]:.2f} kcal/mol, MW={mw[idx]:.0f}, logP={logp[idx]:.1f}, HBD={hbd[idx]}, HBA={hba[idx]}")

# ─── 6. BINDING POSE CLUSTERING ──────────────────────────────
print("\n[Clustering] Clustering binding poses of top hits...")

top20_idx = np.argsort(scores)[:20]
top20_poses = [best_poses[i] for i in top20_idx]

# Represent each pose by its centroid
pose_centroids = np.array([p.mean(axis=0) for p in top20_poses])
D_poses = cdist(pose_centroids, pose_centroids)

# Hierarchical clustering
Z_poses = scipy_linkage(pose_centroids, method='average')
pose_labels = fcluster(Z_poses, t=3.0, criterion='distance')
n_clusters = len(np.unique(pose_labels))
print(f"  Top 20 poses → {n_clusters} binding mode clusters")
for cl in np.unique(pose_labels):
    members = np.where(pose_labels == cl)[0]
    best_in_cluster = top20_idx[members[np.argmin(scores[top20_idx[members]])]]
    print(f"    Cluster {cl}: {len(members)} poses, best=CPMD{best_in_cluster:04d} ({scores[best_in_cluster]:.2f} kcal/mol)")

# ─── 7. ADMET FILTERING ──────────────────────────────────────
print("\n[ADMET] Applying ADMET filters to hits...")

# Simple ADMET rules
admet_pass = (
    lipinski_pass &
    (tpsa < 140) &
    (rotatable_bonds <= 10) &
    (logp > 0) & (logp < 5)
)

hits_admet = hits & admet_pass
print(f"  ADMET-passing hits: {hits_admet.sum()}/{n_hits}")
print(f"  Final candidates: {hits_admet.sum()}")

if hits_admet.sum() > 0:
    best_candidate = np.argmin(scores[hits_admet])
    best_idx_global = np.where(hits_admet)[0][best_candidate]
    print(f"  Best candidate: CPMD{best_idx_global:04d}")
    print(f"    Score: {scores[best_idx_global]:.2f} kcal/mol")
    print(f"    MW={mw[best_idx_global]:.0f}, logP={logp[best_idx_global]:.1f}, TPSA={tpsa[best_idx_global]:.0f}")

# ─── 8. VISUALIZATION ────────────────────────────────────────
print("\n[Viz] Generating dashboard...")

fig = plt.figure(figsize=(18, 14))
fig.patch.set_facecolor('#0a0a0a')
gs_main = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.4)

# Panel 1: Protein structure (2D projection)
ax1 = fig.add_subplot(gs_main[0, 0])
ax1.set_facecolor('#111111')
ax1.scatter(protein_coords[::5, 0], protein_coords[::5, 1],
            c='#607D8B', s=3, alpha=0.4, label='Protein')
ax1.scatter(pocket_centers[:, 0], pocket_centers[:, 1],
            c='#E9ED4C', s=100, marker='*', zorder=5, label='Pockets')
ax1.set_xlabel('X (Å)', color='white', fontsize=9)
ax1.set_ylabel('Y (Å)', color='white', fontsize=9)
ax1.set_title('Protein Structure & Pockets', color='white', fontsize=10, fontweight='bold')
ax1.tick_params(colors='white', labelsize=7)
for spine in ax1.spines.values():
    spine.set_color('#333333')
ax1.legend(fontsize=7, facecolor='#222222', labelcolor='white')

# Panel 2: Score distribution
ax2 = fig.add_subplot(gs_main[0, 1])
ax2.set_facecolor('#111111')
ax2.hist(scores[~hits], bins=25, color='#607D8B', alpha=0.7, label='Non-hits')
ax2.hist(scores[hits], bins=10, color='#FF5722', alpha=0.9, label=f'Hits (n={n_hits})')
ax2.axvline(x=hit_threshold, color='yellow', linestyle='--', linewidth=1, label=f'Threshold ({hit_threshold:.1f})')
ax2.set_xlabel('Docking Score (kcal/mol)', color='white', fontsize=9)
ax2.set_ylabel('Count', color='white', fontsize=9)
ax2.set_title('Docking Score Distribution', color='white', fontsize=10, fontweight='bold')
ax2.tick_params(colors='white', labelsize=7)
for spine in ax2.spines.values():
    spine.set_color('#333333')
ax2.legend(fontsize=7, facecolor='#222222', labelcolor='white')

# Panel 3: Score vs MW
ax3 = fig.add_subplot(gs_main[0, 2])
ax3.set_facecolor('#111111')
sc = ax3.scatter(mw, scores, c=logp, cmap='RdYlGn', s=8, alpha=0.7, vmin=-2, vmax=6)
plt.colorbar(sc, ax=ax3, label='logP').ax.yaxis.set_tick_params(color='white', labelcolor='white')
ax3.set_xlabel('Molecular Weight (Da)', color='white', fontsize=9)
ax3.set_ylabel('Docking Score (kcal/mol)', color='white', fontsize=9)
ax3.set_title('Score vs MW (colored by logP)', color='white', fontsize=10, fontweight='bold')
ax3.tick_params(colors='white', labelsize=7)
for spine in ax3.spines.values():
    spine.set_color('#333333')

# Panel 4: Top 10 compounds
ax4 = fig.add_subplot(gs_main[1, 0])
ax4.set_facecolor('#111111')
top10_scores = scores[top10_idx]
top10_labels = [f'CPMD{i:04d}' for i in top10_idx]
bars = ax4.barh(range(10), top10_scores[::-1], color='#FF5722', alpha=0.85)
ax4.set_yticks(range(10))
ax4.set_yticklabels(top10_labels[::-1], color='white', fontsize=7)
ax4.set_xlabel('Docking Score (kcal/mol)', color='white', fontsize=9)
ax4.set_title('Top 10 Compounds', color='white', fontsize=10, fontweight='bold')
ax4.tick_params(colors='white', labelsize=7)
for spine in ax4.spines.values():
    spine.set_color('#333333')

# Panel 5: Pose clustering
ax5 = fig.add_subplot(gs_main[1, 1])
ax5.set_facecolor('#111111')
cluster_colors = plt.cm.Set1(np.linspace(0, 1, n_clusters))
for ci, cl in enumerate(np.unique(pose_labels)):
    members = np.where(pose_labels == cl)[0]
    ax5.scatter(pose_centroids[members, 0], pose_centroids[members, 1],
                c=[cluster_colors[ci]], s=60, alpha=0.8, label=f'Cluster {cl}')
ax5.set_xlabel('X (Å)', color='white', fontsize=9)
ax5.set_ylabel('Y (Å)', color='white', fontsize=9)
ax5.set_title(f'Binding Pose Clusters ({n_clusters} modes)', color='white', fontsize=10, fontweight='bold')
ax5.tick_params(colors='white', labelsize=7)
for spine in ax5.spines.values():
    spine.set_color('#333333')
ax5.legend(fontsize=7, facecolor='#222222', labelcolor='white')

# Panel 6: ADMET radar
ax6 = fig.add_subplot(gs_main[1, 2])
ax6.set_facecolor('#111111')
# Compare top hit vs average
top_hit_idx = top10_idx[0]
props = ['MW/500', 'logP/5', 'HBD/5', 'HBA/10', 'RotB/10', 'TPSA/140']
top_vals = [mw[top_hit_idx]/500, logp[top_hit_idx]/5, hbd[top_hit_idx]/5,
            hba[top_hit_idx]/10, rotatable_bonds[top_hit_idx]/10, tpsa[top_hit_idx]/140]
avg_vals = [mw.mean()/500, logp.mean()/5, hbd.mean()/5,
            hba.mean()/10, rotatable_bonds.mean()/10, tpsa.mean()/140]
x = np.arange(len(props))
ax6.bar(x - 0.2, top_vals, 0.35, color='#FF5722', alpha=0.8, label=f'CPMD{top_hit_idx:04d}')
ax6.bar(x + 0.2, avg_vals, 0.35, color='#607D8B', alpha=0.8, label='Library avg')
ax6.axhline(y=1.0, color='yellow', linestyle='--', linewidth=0.8, label='Lipinski limit')
ax6.set_xticks(x)
ax6.set_xticklabels(props, rotation=45, ha='right', color='white', fontsize=7)
ax6.set_ylabel('Normalized Value', color='white', fontsize=9)
ax6.set_title('ADMET Properties', color='white', fontsize=10, fontweight='bold')
ax6.tick_params(colors='white', labelsize=7)
for spine in ax6.spines.values():
    spine.set_color('#333333')
ax6.legend(fontsize=7, facecolor='#222222', labelcolor='white')

# Panel 7: Ligand efficiency
ax7 = fig.add_subplot(gs_main[2, 0])
ax7.set_facecolor('#111111')
le = -scores / n_heavy_atoms  # Ligand efficiency
ax7.scatter(n_heavy_atoms, le, c=np.where(hits, '#FF5722', '#607D8B'), s=8, alpha=0.6)
ax7.axhline(y=0.3, color='yellow', linestyle='--', linewidth=0.8, label='LE=0.3 threshold')
ax7.set_xlabel('Heavy Atom Count', color='white', fontsize=9)
ax7.set_ylabel('Ligand Efficiency (kcal/mol/atom)', color='white', fontsize=9)
ax7.set_title('Ligand Efficiency', color='white', fontsize=10, fontweight='bold')
ax7.tick_params(colors='white', labelsize=7)
for spine in ax7.spines.values():
    spine.set_color('#333333')
ax7.legend(fontsize=7, facecolor='#222222', labelcolor='white')

# Panel 8: H-bond vs score
ax8 = fig.add_subplot(gs_main[2, 1])
ax8.set_facecolor('#111111')
total_hb = hbd + hba
ax8.scatter(total_hb, scores, c=np.where(hits, '#FF5722', '#607D8B'), s=8, alpha=0.6)
ax8.set_xlabel('Total H-bond Capacity (HBD+HBA)', color='white', fontsize=9)
ax8.set_ylabel('Docking Score (kcal/mol)', color='white', fontsize=9)
r_hb, p_hb = stats.pearsonr(total_hb, scores)
ax8.set_title(f'H-bond vs Score (r={r_hb:.2f})', color='white', fontsize=10, fontweight='bold')
ax8.tick_params(colors='white', labelsize=7)
for spine in ax8.spines.values():
    spine.set_color('#333333')

# Panel 9: Summary
ax9 = fig.add_subplot(gs_main[2, 2])
ax9.set_facecolor('#111111')
ax9.axis('off')
summary = [
    "MolecularDockingEngine v1.0",
    "",
    f"Protein: {N_RESIDUES} residues",
    f"Binding pockets: {len(top_pockets)}",
    f"Pocket volume: {pocket_volumes[0]:.0f} Å³",
    "",
    f"Library: {N_LIGANDS} compounds",
    f"Lipinski-pass: {lipinski_pass.sum()} ({100*lipinski_pass.mean():.0f}%)",
    "",
    f"Hits (top 10%): {n_hits}",
    f"ADMET-pass hits: {hits_admet.sum()}",
    "",
    f"Best compound: CPMD{top10_idx[0]:04d}",
    f"  Score: {scores[top10_idx[0]]:.2f} kcal/mol",
    f"  MW: {mw[top10_idx[0]]:.0f} Da",
    f"  logP: {logp[top10_idx[0]]:.1f}",
    "",
    f"Binding modes: {n_clusters} clusters",
]
for i, line in enumerate(summary):
    color = '#E9ED4C' if i == 0 else 'white'
    ax9.text(0.05, 0.97 - i * 0.055, line, transform=ax9.transAxes,
             color=color, fontsize=8.5, va='top',
             fontweight='bold' if i == 0 else 'normal')

fig.suptitle('MolecularDockingEngine: Virtual Screening Dashboard',
             color='white', fontsize=14, fontweight='bold', y=0.98)

plt.savefig('/workspace/docking_dashboard.png', dpi=150, bbox_inches='tight',
            facecolor='#0a0a0a')
plt.close()
print("  Dashboard saved.")

print("\n" + "=" * 60)
print("MolecularDockingEngine COMPLETE")
print(f"  Protein: {N_RESIDUES} residues, {len(top_pockets)} pockets")
print(f"  Library: {N_LIGANDS} compounds screened")
print(f"  Hits: {n_hits} ({100*hits.mean():.0f}%)")
print(f"  ADMET-pass hits: {hits_admet.sum()}")
print(f"  Best: CPMD{top10_idx[0]:04d} ({scores[top10_idx[0]]:.2f} kcal/mol)")
print(f"  Binding modes: {n_clusters} clusters")
print("=" * 60)
