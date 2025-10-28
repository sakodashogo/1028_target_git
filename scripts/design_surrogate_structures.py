#!/usr/bin/env python3
"""
scripts/design_surrogate_structures.py
# ... (rest of the docstring and imports remain the same) ...
"""
import sys
import json
from pathlib import Path
import argparse
import numpy as np
from itertools import combinations, product, permutations
from collections import defaultdict
from typing import Dict, List, Tuple, Optional, Set
from tqdm import tqdm
import random
import io
import traceback # tracebackを追加して詳細なエラー情報を取得

# --- ASE (Atomic Simulation Environment) のインポート ---
# (Import statements remain the same)
try:
    from ase import Atoms
    from ase.build import bulk, surface, molecule, make_supercell
    from ase.spacegroup import crystal as ase_crystal
    from ase.io import read, write
    from ase.data import covalent_radii, atomic_numbers, reference_states # reference_states を追加
    from ase.calculators.lj import LennardJones
    from ase.optimize import BFGS
    from ase.filters import ExpCellFilter
except ImportError:
    print("Error: ASE is required for this script. Please install it (`pip install ase`).", file=sys.stderr)
    sys.exit(1)

# --- プロジェクトルートを解決し、sys.pathに追加 ---
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from hdnnp import config as hdnnp_config

# --- ANSIカラーコード ---
RESET = "\033[0m"
BOLD = "\033[1m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
CYAN = "\033[36m"

# log関数 (変更なし)
def log(message, level="INFO", file_handle=None):
    colors = {"INFO": GREEN, "WARN": YELLOW, "ERROR": RED, "DEBUG": CYAN}
    log_entry = f"{colors.get(level, RESET)}[{level}]{RESET} {message}"
    tqdm.write(log_entry, file=sys.stderr)
    if file_handle:
        plain_message = f"[{level}] {message}"
        file_handle.write(plain_message + '\n')

# get_geometry_from_atoms 関数 (変更なし)
def get_geometry_from_atoms(atoms: Atoms) -> Tuple[Dict[str, List[float]], Dict[str, List[float]]]:
    # ... (function content remains the same) ...
    distances = defaultdict(list)
    angles = defaultdict(list)
    symbols = atoms.get_chemical_symbols()
    n_atoms = len(atoms)

    all_dists = atoms.get_all_distances(mic=True)
    for i, j in combinations(range(n_atoms), 2):
        pair_name = "-".join(sorted([symbols[i], symbols[j]]))
        distances[pair_name].append(all_dists[i, j])

    for j in range(n_atoms):
        neighbors = [i for i in range(n_atoms) if i != j]
        if len(neighbors) < 2:
            continue
        neighbor_indices_with_dist = []
        for i in neighbors:
            dist_vec = atoms.positions[i] - atoms.positions[j]
            dist_vec -= atoms.cell.scaled_positions(dist_vec).round() @ atoms.cell
            neighbor_indices_with_dist.append((i, np.linalg.norm(dist_vec)))

        neighbor_indices_with_dist.sort(key=lambda x: x[1])
        nearby_neighbors = [idx for idx, dist in neighbor_indices_with_dist[:10]] # 近接10原子に絞る

        if len(nearby_neighbors) < 2:
            continue

        for i_idx, k_idx in combinations(nearby_neighbors, 2):
            try:
                angle = atoms.get_angle(i_idx, j, k_idx, mic=True)
                center_species = symbols[j]
                neighbor_species = sorted([symbols[i_idx], symbols[k_idx]])
                triplet_name = f"{'-'.join(neighbor_species)}-({center_species})"
                angles[triplet_name].append(angle)
            except Exception as e_angle:
                # log(f"DEBUG: Could not calculate angle for triplet {i_idx}-{j}-{k_idx}: {e_angle}", "DEBUG")
                continue # エラーが出ても処理を続ける
    return distances, angles

# score_structure 関数 (変更なし)
def score_structure(atoms: Atoms, target_motifs: dict, structure_name: str, file_handle=None, relevant_elements: Optional[Set[str]] = None) -> float:
    # ... (function content remains the same) ...
    if len(atoms) == 0:
        return 0.0

    distances, angles = get_geometry_from_atoms(atoms)
    score = 0.0
    min_dist_penalty = 0.0
    close_pairs_info = []

    all_dists = atoms.get_all_distances(mic=True)
    symbols = atoms.get_chemical_symbols()
    for i, j in combinations(range(len(atoms)), 2):
        min_allowed_dist = (covalent_radii[atomic_numbers[symbols[i]]] + covalent_radii[atomic_numbers[symbols[j]]]) * 0.85
        if all_dists[i, j] < min_allowed_dist:
            penalty_value = 50 * (min_allowed_dist - all_dists[i, j])**2
            min_dist_penalty += penalty_value
            close_pairs_info.append(f"  - Atoms {i}({symbols[i]})-{j}({symbols[j]}): dist={all_dists[i, j]:.3f}Å < {min_allowed_dist:.3f}Å (Penalty: {-penalty_value:.2f})")

    if min_dist_penalty > 0:
        penalty_msg = f"Applying penalty {-min_dist_penalty:.2f} for close atoms in structure '{structure_name}':"
        log_level = "WARN" if min_dist_penalty > 10 else "DEBUG"
        log(penalty_msg, level=log_level, file_handle=file_handle)
        # 詳細な近接ペア情報をデバッグレベルで出力
        if close_pairs_info:
             for info in close_pairs_info:
                 log(info, level="DEBUG", file_handle=file_handle)
    score -= min_dist_penalty

    motif_contributions = []
    motifs_found_count = 0
    # Process target distances
    for motif in target_motifs.get("target_distances", []):
        pair_elements = set(motif["pair"].split('-'))
        # Filter motifs based on relevant_elements if provided
        if relevant_elements is not None and not pair_elements.issubset(relevant_elements):
            continue
        count = sum(1 for d in distances.get(motif["pair"], []) if motif["range"][0] <= d < motif["range"][1])
        if count > 0:
            contribution = motif["score"] * count
            score += contribution
            motif_contributions.append(f"  - Dist '{motif['pair']}' [{motif['range'][0]:.2f}-{motif['range'][1]:.2f}]: count={count}, score_contrib={contribution:+.2f}")
            motifs_found_count += 1

    # Process target angles
    for motif in target_motifs.get("target_angles", []):
        # Extract elements involved in the triplet
        triplet_elements = set(motif["triplet"].replace('(','').replace(')','').split('-'))
        # Filter motifs based on relevant_elements if provided
        if relevant_elements is not None and not triplet_elements.issubset(relevant_elements):
            continue
        count = sum(1 for a in angles.get(motif["triplet"], []) if motif["range"][0] <= a < motif["range"][1])
        if count > 0:
            contribution = motif["score"] * count
            score += contribution
            motif_contributions.append(f"  - Angle '{motif['triplet']}' [{motif['range'][0]:.1f}-{motif['range'][1]:.1f}]: count={count}, score_contrib={contribution:+.2f}")
            motifs_found_count += 1

    final_score = score

    # Log contributions if any motifs were found
    if motifs_found_count > 0 and motif_contributions:
        log_prefix = f"Motif contributions for '{structure_name}' (found {motifs_found_count} types)"
        if relevant_elements:
             log_prefix += f" (filtered for {relevant_elements})"
        log(log_prefix + f", Final Score={final_score:.4f}:", level="DEBUG", file_handle=file_handle)
        # Log each contribution at DEBUG level
        for contrib_line in motif_contributions:
             log(contrib_line, level="DEBUG", file_handle=file_handle)

    return final_score


# === 構造生成関数 ===
# (generate_elemental_candidates, generate_simple_prototype_candidates は変更なし)
def generate_elemental_candidates(species_list: List[str]):
    """1) 元素金属・単体の代表相"""
    # ... (function content remains the same) ...
    crystal_structures = ['fcc', 'bcc', 'hcp', 'sc', 'diamond']
    elemental_phases = {}
    crystal_structures_to_try = set(crystal_structures) # Use a set for efficient addition

    for el in species_list:
        try:
            num = atomic_numbers[el]
            if num in reference_states:
                ref = reference_states[num]
                if ref and ref.get('symmetry'):
                    phase_name = ref['symmetry'].lower()
                    elemental_phases[el] = phase_name
                    # Add potentially valid structures if known to ASE bulk or ase_crystal
                    if phase_name in ['graphite', 'a7', 'a10']: # Add specific known names
                        crystal_structures_to_try.add(phase_name)
            else:
                ref = None
        except KeyError:
             log(f"DEBUG: Element '{el}' not found in ase.data.atomic_numbers or reference_states.", level="DEBUG")
             continue # Skip element if basic data missing


    lattice_constants = np.linspace(2.5, 6.0, 10)
    log("Generating 1-component candidates (Elemental Phases)...", level="DEBUG")

    for crystal_structure_name, element, a in product(crystal_structures_to_try, species_list, lattice_constants):
        try:
            atoms = None
            name_suffix = f"{element}_{crystal_structure_name}_a{a:.2f}"
            log(f"DEBUG: Trying elemental: {name_suffix}", level="DEBUG")
            if crystal_structure_name == 'hcp':
                for ca_ratio in [1.587, 1.633, 1.8]:
                    try:
                        atoms = bulk(element, 'hcp', a=a, c=a*ca_ratio)
                        hcp_name = f"{element}_hcp_a{a:.2f}_ca{ca_ratio:.3f}"
                        if atoms:
                            yield atoms, hcp_name
                            log(f"DEBUG: Successfully generated elemental: {hcp_name}", level="DEBUG")
                    except Exception as e_hcp:
                         log(f"WARN: Failed generating hcp {element} a={a:.2f}, ca={ca_ratio:.3f}: {e_hcp}", level="WARN")
            elif crystal_structure_name == 'a7':
                 try:
                    # Create generic A7 structure (like Arsenic)
                    atoms = ase_crystal('As', basis=[(0.226, 0.226, 0.226)], spacegroup=166,
                                    cellpar=[4.13, 4.13, 4.13, 58.0, 58.0, 58.0])
                    # Set the correct element and scale
                    atoms.set_chemical_symbols([element] * len(atoms))
                    atoms.set_cell(atoms.cell * (a/4.13), scale_atoms=True)
                    a7_name = f"{element}_A7_scaled_a{a:.2f}"
                    yield atoms, a7_name
                    log(f"DEBUG: Successfully generated elemental A7: {a7_name}", level="DEBUG")
                 except Exception as e_a7:
                    log(f"WARN: Failed generating A7 {element} scaled_a={a:.2f}: {e_a7}\n{traceback.format_exc()}", level="WARN")
            elif crystal_structure_name == 'a10': # Example for Hg structure type (can apply to others)
                try:
                    atoms = ase_crystal(element, basis=[(0, 0.75, 0.125)], spacegroup=141, # I4_1/amd
                                    cellpar=[a, a, a*0.546, 90, 90, 90]) # Using a typical c/a ratio
                    a10_name = f"{element}_A10_a{a:.2f}"
                    yield atoms, a10_name
                    log(f"DEBUG: Successfully generated elemental A10: {a10_name}", level="DEBUG")
                except Exception as e_a10:
                    log(f"WARN: Failed generating A10 {element} a={a:.2f}: {e_a10}\n{traceback.format_exc()}", level="WARN")
            else: # fcc, bcc, sc, diamond, graphite, etc.
                # Determine if cubic argument is needed
                is_cubic_structure = crystal_structure_name in ['fcc','bcc','sc','diamond']
                atoms = bulk(element, crystalstructure=crystal_structure_name, a=a, cubic=is_cubic_structure)
                if atoms:
                    yield atoms, name_suffix
                    log(f"DEBUG: Successfully generated elemental: {name_suffix}", level="DEBUG")
        except Exception as e:
            # Catch potential errors if bulk doesn't recognize a name added from reference_states
            log(f"WARN: Failed generating elemental {element} {crystal_structure_name} a={a:.2f}: {e}\n{traceback.format_exc()}", level="WARN")
            continue

def generate_simple_prototype_candidates(species_list: List[str]):
    """2) 単純原型構造 (二元系中心)"""
    # ... (function content remains the same) ...
    lattice_constants = np.linspace(3.0, 7.0, 10)
    log("Generating 2-component candidates (Simple Prototypes)...", level="DEBUG")
    if len(species_list) < 2: return

    prototypes_11 = {'rocksalt': True, 'cscl': True, 'zincblende': True, 'wurtzite': False}
    crystal_code_nias = 'B81' # Code for NiAs
    crystal_code_rutile = 'C4' # Code for Rutile
    crystal_code_corundum = 'D51' # Code for Corundum

    for (el1, el2), a in product(combinations(species_list, 2), lattice_constants):
        # 1:1 化学量論
        for crystal_name, is_cubic in prototypes_11.items():
            try:
                atoms = None
                formula = f'{el1}{el2}'
                name_suffix = f"{formula}_{crystal_name}_a{a:.2f}"
                log(f"DEBUG: Trying prototype 1:1 ({crystal_name}): {name_suffix}", level="DEBUG")

                if crystal_name == 'wurtzite':
                    ideal_ca_ratio = np.sqrt(8.0/3.0) # Approx 1.633
                    atoms = bulk(formula, crystalstructure=crystal_name, a=a, c=a*ideal_ca_ratio)
                else:
                    atoms = bulk(formula, crystalstructure=crystal_name, a=a, cubic=is_cubic)

                if atoms:
                    yield atoms, name_suffix
                    log(f"DEBUG: Successfully generated prototype: {name_suffix}", level="DEBUG")
                    # Also try reversed stoichiometry for non-CsCl types
                    if crystal_name != 'cscl':
                         atoms_rev = atoms.copy()
                         atoms_rev.set_chemical_symbols([el2 if s==el1 else el1 for s in atoms.get_chemical_symbols()])
                         name_rev = f"{el2}{el1}_{crystal_name}_a{a:.2f}"
                         log(f"DEBUG: Trying prototype 1:1 ({crystal_name}) (reversed): {name_rev}", level="DEBUG")
                         yield atoms_rev, name_rev
                         log(f"DEBUG: Successfully generated prototype: {name_rev}", level="DEBUG")
            except ValueError as ve:
                 if f"Unknown structure: {crystal_name}" in str(ve):
                     log(f"DEBUG: bulk does not recognize '{crystal_name}' for {formula}. Skipping.", level="DEBUG")
                 else:
                     log(f"WARN: Failed generating prototype {formula} {crystal_name} a={a:.2f}: {ve}\n{traceback.format_exc()}", level="WARN")
            except Exception as e:
                log(f"WARN: Failed generating prototype {formula} {crystal_name} a={a:.2f}: {e}\n{traceback.format_exc()}", level="WARN")
            continue # Continue to next prototype or element pair

        # --- NiAs (B81) structure using ase_crystal ---
        crystal_name_orig = 'NiAs'
        try:
            ca_ratio_nias = 1.3 # Approximate c/a ratio for NiAs structure
            name_suffix = f"{el1}{el2}_{crystal_code_nias}_a{a:.2f}"
            log(f"DEBUG: Trying prototype 1:1 ({crystal_name_orig} via ase_crystal): {name_suffix}", level="DEBUG")
            atoms = ase_crystal([el1, el2], # Define elements
                                basis=[(0, 0, 0), (1/3, 2/3, 1/4)], # Wyckoff 2a, 2c
                                spacegroup=194, # P6_3/mmc
                                cellpar=[a, a, a * ca_ratio_nias, 90, 90, 120],
                                onduplicates='warn') # Primitive cell has 2 atoms
            # The conventional cell might have 4 atoms if ASE uses it. Adjust symbols accordingly.
            if len(atoms) == 4: atoms.set_chemical_symbols([el1, el1, el2, el2]) # Assuming conventional cell
            elif len(atoms) == 2: atoms.set_chemical_symbols([el1, el2]) # Assuming primitive cell
            else: atoms = None # Unexpected number of atoms

            if atoms:
                yield atoms, name_suffix
                log(f"DEBUG: Successfully generated prototype: {name_suffix}", level="DEBUG")
                # Also try reversed stoichiometry
                name_rev = f"{el2}{el1}_{crystal_code_nias}_a{a:.2f}"
                log(f"DEBUG: Trying prototype 1:1 ({crystal_name_orig} via ase_crystal) (reversed): {name_rev}", level="DEBUG")
                atoms_rev = atoms.copy()
                if len(atoms_rev)==4: atoms_rev.set_chemical_symbols([el2, el2, el1, el1])
                elif len(atoms_rev)==2: atoms_rev.set_chemical_symbols([el2, el1])
                yield atoms_rev, name_rev
                log(f"DEBUG: Successfully generated prototype: {name_rev}", level="DEBUG")
        except Exception as e:
            log(f"WARN: Failed generating prototype {crystal_code_nias} ({crystal_name_orig}) {el1}{el2} a={a:.2f} via ase_crystal: {e}\n{traceback.format_exc()}", level="WARN")

        # 1:2 or 2:1 化学量論
        prototypes_12 = ['fluorite'] # Only Fluorite reliably works with bulk by name

        for crystal_name in prototypes_12:
            try:
                # A B2 (e.g., CaF2 structure type)
                stoich = f'{el1}{el2}2'
                name_suffix = f"{stoich}_{crystal_name}_a{a:.2f}"
                log(f"DEBUG: Trying prototype 1:2 ({crystal_name}): {name_suffix}", level="DEBUG")
                atoms = bulk(stoich, crystalstructure=crystal_name, a=a, cubic=True)
                if atoms:
                    yield atoms, name_suffix
                    log(f"DEBUG: Successfully generated prototype: {name_suffix}", level="DEBUG")

                # A2 B (Anti-Fluorite, e.g., Li2O structure type)
                stoich_rev = f'{el2}{el1}2' # Note the element order swap
                name_suffix_rev = f"{stoich_rev}_{crystal_name}_a{a:.2f}"
                log(f"DEBUG: Trying prototype 2:1 (Anti-{crystal_name}): {name_suffix_rev}", level="DEBUG")
                atoms_rev = bulk(stoich_rev, crystalstructure=crystal_name, a=a, cubic=True)
                if atoms_rev:
                    yield atoms_rev, name_suffix_rev
                    log(f"DEBUG: Successfully generated prototype: {name_suffix_rev}", level="DEBUG")
            except ValueError as ve:
                 if f"Unknown structure: {crystal_name}" in str(ve):
                     log(f"DEBUG: bulk does not recognize '{crystal_name}'. Skipping.", level="DEBUG")
                 else:
                     log(f"WARN: Failed generating prototype {crystal_name} {el1}{el2}2/{el2}{el1}2 a={a:.2f}: {ve}\n{traceback.format_exc()}", level="WARN")
            except Exception as e:
                log(f"WARN: Failed generating prototype {crystal_name} {el1}{el2}2/{el2}{el1}2 a={a:.2f}: {e}\n{traceback.format_exc()}", level="WARN")
            continue # Continue to next prototype or pair

        # --- Rutile (C4) structure using ase_crystal ---
        crystal_name_orig = 'Rutile'
        try:
            ca_ratio_rutile = 0.644 # Typical c/a ratio for Rutile
            rutile_x = 0.305 # Wyckoff 4f internal parameter x

            # A B2 (el1=A, el2=B, e.g., TiO2)
            stoich = f'{el1}{el2}2'
            name_suffix = f"{stoich}_{crystal_code_rutile}_a{a:.2f}"
            log(f"DEBUG: Trying prototype 1:2 ({crystal_name_orig} via ase_crystal): {name_suffix}", level="DEBUG")
            atoms = ase_crystal([el1, el2], # Define elements
                                basis=[(0, 0, 0), (rutile_x, rutile_x, 0)], # Wyckoff 2a, 4f
                                spacegroup=136, # P4_2/mnm
                                cellpar=[a, a, a * ca_ratio_rutile, 90, 90, 90],
                                onduplicates='warn')
            # ASE typically generates 6 atoms for the conventional cell
            if len(atoms) == 6:
                # Assign symbols based on Wyckoff positions (2a for el1, 4f for el2)
                symbols_ordered = [''] * 6
                pos = atoms.get_scaled_positions()
                site_2a_found = 0
                site_4f_found = 0
                for i in range(6):
                    # Check for 2a sites (0,0,0) and (0.5,0.5,0.5)
                    if np.allclose(pos[i], [0,0,0], atol=0.01) or np.allclose(pos[i], [0.5,0.5,0.5], atol=0.01):
                        symbols_ordered[i] = el1; site_2a_found += 1
                    # Check for 4f sites based on z-coordinate (approx 0 or 0.5)
                    elif np.isclose(pos[i][2], 0, atol=0.01) or np.isclose(pos[i][2], 0.5, atol=0.01):
                        symbols_ordered[i] = el2; site_4f_found += 1
                # If assignment looks correct, apply it; otherwise, use default
                if site_2a_found == 2 and site_4f_found == 4 and all(symbols_ordered):
                     atoms.set_chemical_symbols(symbols_ordered)
                else: atoms.set_chemical_symbols([el1]*2 + [el2]*4) # Default assignment
            else: atoms = None # Unexpected number of atoms

            if atoms:
                yield atoms, name_suffix
                log(f"DEBUG: Successfully generated prototype: {name_suffix}", level="DEBUG")

            # A2 B (el2=A, el1=B, Anti-Rutile)
            stoich_rev = f'{el2}{el1}2'
            name_suffix_rev = f"{stoich_rev}_{crystal_code_rutile}_a{a:.2f}"
            log(f"DEBUG: Trying prototype 2:1 (Anti-{crystal_name_orig} via ase_crystal): {name_suffix_rev}", level="DEBUG")
            if atoms: # Reuse structure if first one was created
                atoms_rev = atoms.copy()
                # Swap symbols based on the previously determined order
                symbols_rev_ordered = [el2 if s == el1 else el1 for s in atoms.get_chemical_symbols()]
                atoms_rev.set_chemical_symbols(symbols_rev_ordered)
                yield atoms_rev, name_suffix_rev
                log(f"DEBUG: Successfully generated prototype: {name_suffix_rev}", level="DEBUG")

        except Exception as e:
            log(f"WARN: Failed generating prototype {crystal_code_rutile} ({crystal_name_orig}) {el1}{el2}2/{el2}{el1}2 a={a:.2f} via ase_crystal: {e}\n{traceback.format_exc()}", level="WARN")


        # --- Corundum (D51) structure using ase_crystal ---
        crystal_name_orig = 'Corundum'
        try:
             ca_ratio_corundum = 2.7 # Approximate c/a ratio for hexagonal setting
             # A2 B3 (el1=A, el2=B, e.g., Al2O3)
             stoich = f'{el1}2{el2}3'
             name_suffix = f"{stoich}_{crystal_code_corundum}_a{a:.2f}"
             log(f"DEBUG: Trying prototype 2:3 ({crystal_name_orig} via ase_crystal): {name_suffix}", level="DEBUG")
             # Wyckoff 12c (Al) and 18e (O) in R-3c (No. 167)
             # Using basis vectors from Materials Project for Al2O3 mp-1143
             basis_atoms = [(0, 0, 0.352), # Wyckoff 12c position representative
                            (0.306, 0, 0.25)] # Wyckoff 18e position representative
             atoms = ase_crystal([el1, el2], # Define elements
                                basis=basis_atoms,
                                spacegroup=167, # R-3c
                                cellpar=[a, a, a * ca_ratio_corundum, 90, 90, 120], # Hexagonal cell parameters
                                onduplicates='warn')

             # Conventional hexagonal cell should have 30 atoms (12 el1, 18 el2)
             if len(atoms) == 30: atoms.set_chemical_symbols([el1]*12 + [el2]*18)
             else: atoms = None # Unexpected atom count

             if atoms:
                 yield atoms, name_suffix
                 log(f"DEBUG: Successfully generated prototype: {name_suffix}", level="DEBUG")

             # A3 B2 (Anti-Corundum?) - Less common, skipping generation for now
             # stoich_rev = f'{el2}2{el1}3'

        except Exception as e:
             log(f"WARN: Failed generating prototype {crystal_code_corundum} ({crystal_name_orig}) {el1}2{el2}3 a={a:.2f} via ase_crystal: {e}\n{traceback.format_exc()}", level="WARN")
             pass # Continue if this specific type fails


# --- ★★★ 修正箇所 ★★★ ---
# generate_intermetallic_candidates (ホイスラー合金生成部分を強化)
def generate_intermetallic_candidates(species_list: List[str]):
    """3) 金属間化合物の規則相・ホイスラー群"""
    lattice_constants = np.linspace(3.5, 6.5, 8)
    log("Generating candidates (Intermetallics & Heuslers)...", level="DEBUG")
    # L10, L12 (二元系)
    # ...(L10, L12 の生成部分は変更なし)...
    if len(species_list) >= 2:
        for (el1, el2), a in product(combinations(species_list, 2), lattice_constants):
            # L10
            try:
                name = f"{el1}{el2}_L10_a{a:.2f}"
                log(f"DEBUG: Trying L10: {name}", level="DEBUG")
                atoms = bulk(f'{el1}{el2}', 'L10', a=a)
                if atoms and len(atoms) > 0: # Check if atoms object is valid
                    yield atoms, name
                    log(f"DEBUG: Successfully generated L10: {name}", level="DEBUG")
                else:
                    log(f"DEBUG: bulk generated None or empty Atoms for L10: {name}", level="DEBUG")
            except ValueError as ve:
                if "Unknown structure: L10" in str(ve): log(f"DEBUG: bulk does not recognize 'L10'. Skipping.", level="DEBUG")
                else: log(f"WARN: Failed generating L10 {el1}{el2} a={a:.2f}: {ve}", level="WARN")
            except Exception as e: log(f"WARN: Failed generating L10 {el1}{el2} a={a:.2f}: {e}", level="WARN")
            # L12 (A3B)
            try:
                name = f"{el1}3{el2}_L12_a{a:.2f}"
                log(f"DEBUG: Trying L12: {name}", level="DEBUG")
                atoms1 = bulk(f'{el1}3{el2}', 'L12', a=a)
                if atoms1 and len(atoms1) > 0: # Check if atoms object is valid
                    yield atoms1, name
                    log(f"DEBUG: Successfully generated L12: {name}", level="DEBUG")
                else:
                    log(f"DEBUG: bulk generated None or empty Atoms for L12: {name}", level="DEBUG")
            except ValueError as ve:
                if "Unknown structure: L12" in str(ve): log(f"DEBUG: bulk does not recognize 'L12'. Skipping.", level="DEBUG")
                else: log(f"WARN: Failed generating L12 {el1}3{el2} a={a:.2f}: {ve}", level="WARN")
            except Exception as e: log(f"WARN: Failed generating L12 {el1}3{el2} a={a:.2f}: {e}", level="WARN")
            # L12 (B3A)
            try:
                name = f"{el2}3{el1}_L12_a{a:.2f}"
                log(f"DEBUG: Trying L12: {name}", level="DEBUG")
                atoms2 = bulk(f'{el2}3{el1}', 'L12', a=a)
                if atoms2 and len(atoms2) > 0: # Check if atoms object is valid
                    yield atoms2, name
                    log(f"DEBUG: Successfully generated L12: {name}", level="DEBUG")
                else:
                    log(f"DEBUG: bulk generated None or empty Atoms for L12: {name}", level="DEBUG")
            except ValueError as ve:
                if "Unknown structure: L12" in str(ve): log(f"DEBUG: bulk does not recognize 'L12'. Skipping.", level="DEBUG")
                else: log(f"WARN: Failed generating L12 {el2}3{el1} a={a:.2f}: {ve}", level="WARN")
            except Exception as e: log(f"WARN: Failed generating L12 {el2}3{el1} a={a:.2f}: {e}", level="WARN")

    # ホイスラー合金 (三元系)
    if len(species_list) >= 3:
        log(f"DEBUG: Generating Heusler candidates for {species_list}...", level="DEBUG")
        heusler_lattice_constants = np.linspace(4.0, 7.5, 8)
        required_set = {'Al', 'Fe', 'Pt'}
        species_subset = [s for s in species_list if s in required_set]
        if len(species_subset) < 3:
            log(f"DEBUG: Skipping Heusler generation as species_list {species_list} does not contain all Al, Fe, Pt.", level="DEBUG")
            return

        for (el1, el2, el3), a in product(permutations(species_subset, 3), heusler_lattice_constants):
            # L21 (Full Heusler, X2YZ - 例: Al2FePt)
            try:
                formula = f'{el1}2{el2}{el3}'
                name = f"{formula}_L21_ase_crystal_a{a:.2f}" # 名前変更
                log(f"DEBUG: Trying L21 (Full Heusler via ase_crystal): {name}", level="DEBUG")
                atoms = ase_crystal(
                    [el1, el2, el3],
                    basis=[(0.25, 0.25, 0.25), (0, 0, 0), (0.5, 0.5, 0.5)],
                    spacegroup=225, cellpar=[a, a, a, 90, 90, 90], onduplicates='warn'
                )
                if atoms is None or len(atoms) == 0:
                     log(f"DEBUG: ase_crystal returned None or empty Atoms for L21: {name}", level="DEBUG")
                     continue

                # ★★★ 堅牢な元素記号割り当て (総数ベース) ★★★
                expected_natoms = 16 # L21 conventional cell
                expected_counts = {el1: 8, el2: 4, el3: 4}
                if len(atoms) == expected_natoms:
                    symbols_l21 = [el1]*8 + [el2]*4 + [el3]*4
                    random.shuffle(symbols_l21) # 位置は保証せず、構成元素が含まれることを優先
                    atoms.set_chemical_symbols(symbols_l21)
                    log(f"DEBUG: Assigned symbols (count-based) for L21: {name}", level="DEBUG")
                    yield atoms, name
                    log(f"DEBUG: Successfully yielded L21: {name}", level="DEBUG")
                else:
                    log(f"WARN: ase_crystal for L21 generated unexpected number of atoms: {len(atoms)} (expected {expected_natoms}) for {name}. Skipping.", level="WARN")

            except Exception as e_l21:
                log(f"WARN: Failed L21 (ase_crystal): {name}: {e_l21}", level="WARN") # traceback removed

            # C1b (Half Heusler, XYZ - 例: AlFePt)
            try:
                formula = f'{el1}{el2}{el3}'
                name = f"{formula}_C1b_ase_crystal_a{a:.2f}" # 名前変更
                log(f"DEBUG: Trying C1b (Half Heusler via ase_crystal): {name}", level="DEBUG")
                atoms = ase_crystal(
                    [el1, el2, el3],
                    basis=[(0, 0, 0), (0.25, 0.25, 0.25), (0.5, 0.5, 0.5)],
                    spacegroup=216, cellpar=[a, a, a, 90, 90, 90], onduplicates='warn'
                )
                if atoms is None or len(atoms) == 0:
                    log(f"DEBUG: ase_crystal returned None or empty Atoms for C1b: {name}", level="DEBUG")
                    continue

                # ★★★ 堅牢な元素記号割り当て (総数ベース) ★★★
                expected_natoms = 12 # C1b conventional cell (4a, 4b, 4c filled)
                expected_counts = {el1: 4, el2: 4, el3: 4}
                if len(atoms) == expected_natoms:
                    symbols_c1b = [el1]*4 + [el2]*4 + [el3]*4
                    random.shuffle(symbols_c1b) # 位置は保証せず、構成元素が含まれることを優先
                    atoms.set_chemical_symbols(symbols_c1b)
                    log(f"DEBUG: Assigned symbols (count-based) for C1b: {name}", level="DEBUG")
                    yield atoms, name
                    log(f"DEBUG: Successfully yielded C1b: {name}", level="DEBUG")
                else:
                    log(f"WARN: ase_crystal for C1b generated unexpected number of atoms: {len(atoms)} (expected {expected_natoms}) for {name}. Skipping.", level="WARN")

            except Exception as e_c1b:
                log(f"WARN: Failed C1b (ase_crystal): {name}: {e_c1b}", level="WARN") # traceback removed
# --- ★★★ 修正箇所ここまで ★★★ ---


# (generate_tcp_candidates, generate_laves_candidates は変更なし)
def generate_tcp_candidates(species_list: List[str]):
    """4) TCP（Frank–Kasper）・関連相"""
    # ... (function content remains the same) ...
    lattice_constants_a = np.linspace(4.0, 9.0, 5)
    log("Generating candidates (TCP Phases)...", level="DEBUG")
    if len(species_list) < 2: return
    for (el1, el2), a in product(combinations(species_list, 2), lattice_constants_a):
        # A15 (Cr3Si type, A3B) - Try 'A15' name
        try:
            name = f"{el1}3{el2}_A15_a{a:.2f}"
            log(f"DEBUG: Trying A15: {name}", level="DEBUG")
            atoms1 = bulk(f'{el1}3{el2}', 'A15', a=a)
            yield atoms1, name
            log(f"DEBUG: Successfully generated A15: {name}", level="DEBUG")
        except ValueError as ve:
            if "Unknown structure: A15" in str(ve): log(f"DEBUG: bulk does not recognize 'A15'. Skipping.", level="DEBUG")
            else: log(f"WARN: Failed A15 {el1}3{el2} a={a:.2f}: {ve}", level="WARN") # traceback removed
        except Exception as e:
             log(f"WARN: Failed A15 {el1}3{el2} a={a:.2f}: {e}", level="WARN") # traceback removed
        try:
            name = f"{el2}3{el1}_A15_a{a:.2f}"
            log(f"DEBUG: Trying A15: {name}", level="DEBUG")
            atoms2 = bulk(f'{el2}3{el1}', 'A15', a=a)
            yield atoms2, name
            log(f"DEBUG: Successfully generated A15: {name}", level="DEBUG")
        except ValueError as ve:
            if "Unknown structure: A15" in str(ve): log(f"DEBUG: bulk does not recognize 'A15'. Skipping.", level="DEBUG")
            else: log(f"WARN: Failed A15 {el2}3{el1} a={a:.2f}: {ve}", level="WARN")
        except Exception as e:
             log(f"WARN: Failed A15 {el2}3{el1} a={a:.2f}: {e}", level="WARN")

def generate_laves_candidates(species_list: List[str]):
    """5) ラーベス相（C14/C15/C36）"""
    # ... (function content remains the same) ...
    lattice_constants = np.linspace(4.0, 8.0, 8)
    log("Generating candidates (Laves Phases, AB2)...", level="DEBUG")
    if len(species_list) < 2: return
    for (el1, el2), a in product(combinations(species_list, 2), lattice_constants):
        stoich = f'{el1}{el2}2'
        stoich_rev = f'{el2}{el1}2'
        # C14 (Hexagonal) - ASE should support 'C14'
        try:
            name = f"{stoich}_C14_a{a:.2f}"
            log(f"DEBUG: Trying C14: {name}", level="DEBUG")
            atoms = bulk(stoich, 'C14', a=a, c=a*1.633) # Using ideal c/a
            yield atoms, name
            log(f"DEBUG: Successfully generated C14: {name}", level="DEBUG")
        except ValueError as ve:
            if "Unknown structure: C14" in str(ve): log(f"DEBUG: bulk does not recognize 'C14'. Skipping.", level="DEBUG")
            else: log(f"WARN: Failed C14 {stoich} a={a:.2f}: {ve}", level="WARN")
        except Exception as e: log(f"WARN: Failed C14 {stoich} a={a:.2f}: {e}", level="WARN")
        try:
            name = f"{stoich_rev}_C14_a{a:.2f}"
            log(f"DEBUG: Trying C14: {name}", level="DEBUG")
            atoms_rev = bulk(stoich_rev, 'C14', a=a, c=a*1.633)
            yield atoms_rev, name
            log(f"DEBUG: Successfully generated C14: {name}", level="DEBUG")
        except ValueError as ve:
            if "Unknown structure: C14" in str(ve): log(f"DEBUG: bulk does not recognize 'C14'. Skipping.", level="DEBUG")
            else: log(f"WARN: Failed C14 {stoich_rev} a={a:.2f}: {ve}", level="WARN")
        except Exception as e: log(f"WARN: Failed C14 {stoich_rev} a={a:.2f}: {e}", level="WARN")
        # C15 (Cubic) - ASE should support 'C15'
        try:
            name = f"{stoich}_C15_a{a:.2f}"
            log(f"DEBUG: Trying C15: {name}", level="DEBUG")
            atoms = bulk(stoich, 'C15', a=a)
            yield atoms, name
            log(f"DEBUG: Successfully generated C15: {name}", level="DEBUG")
        except ValueError as ve:
            if "Unknown structure: C15" in str(ve): log(f"DEBUG: bulk does not recognize 'C15'. Skipping.", level="DEBUG")
            else: log(f"WARN: Failed C15 {stoich} a={a:.2f}: {ve}", level="WARN")
        except Exception as e: log(f"WARN: Failed C15 {stoich} a={a:.2f}: {e}", level="WARN")
        try:
            name = f"{stoich_rev}_C15_a{a:.2f}"
            log(f"DEBUG: Trying C15: {name}", level="DEBUG")
            atoms_rev = bulk(stoich_rev, 'C15', a=a)
            yield atoms_rev, name
            log(f"DEBUG: Successfully generated C15: {name}", level="DEBUG")
        except ValueError as ve:
            if "Unknown structure: C15" in str(ve): log(f"DEBUG: bulk does not recognize 'C15'. Skipping.", level="DEBUG")
            else: log(f"WARN: Failed C15 {stoich_rev} a={a:.2f}: {ve}", level="WARN")
        except Exception as e: log(f"WARN: Failed C15 {stoich_rev} a={a:.2f}: {e}", level="WARN")


# --- ★★★ 修正箇所 ★★★ ---
# generate_doped_alloy_candidates (三元系生成の確認ログ追加)
def generate_doped_alloy_candidates(species_list: List[str]):
    """6) 合金への単一原子ドープ系 (スーパーセルを使用)"""
    # ...(base_structures_mono, supercell_matrices, lattice_constants の定義は変更なし)...
    base_structures_mono = ['fcc', 'bcc']
    base_structures_binary = ['L10', 'L12']
    supercell_matrices = {
        "211": [[2, 0, 0], [0, 1, 0], [0, 0, 1]],
        "121": [[1, 0, 0], [0, 2, 0], [0, 0, 1]],
        "112": [[1, 0, 0], [0, 1, 0], [0, 0, 2]],
        "221": [[2, 0, 0], [0, 2, 0], [0, 0, 1]],
    }
    lattice_constants = np.linspace(2.8, 5.5, 6)
    log("Generating candidates (Single-Doped Alloys)...", level="DEBUG")
    if len(species_list) < 2: return

    # Case 1: 単純金属へのドープ (変更なし)
    # ...(コード変更なし)...
    for host_element in species_list:
        dopant_elements = [el for el in species_list if el != host_element]
        if not dopant_elements: continue
        for base_crystal, a, dopant_element, (sc_name, sc_matrix) in product(
            base_structures_mono, lattice_constants, dopant_elements, supercell_matrices.items()
        ):
            name = f"{host_element}_{base_crystal}_a{a:.2f}_doped_{dopant_element}_sc{sc_name}"
            log(f"DEBUG: Trying doped mono: {name}", level="DEBUG")
            try:
                unit_cell = bulk(host_element, crystalstructure=base_crystal, a=a, cubic=(base_crystal in ['fcc', 'bcc']))
                if not unit_cell:
                    log(f"DEBUG: bulk failed for unit cell (doped mono): {host_element} {base_crystal} a={a:.2f}", level="DEBUG")
                    continue
                super_cell = make_supercell(unit_cell, sc_matrix)
                if not super_cell or len(super_cell) == 0:
                    log(f"DEBUG: make_supercell failed or returned empty (doped mono): {name}", level="DEBUG")
                    continue
                doped_cell = super_cell.copy()
                doped_site_index = 0
                original_symbol = doped_cell[doped_site_index].symbol
                doped_cell[doped_site_index].symbol = dopant_element
                log(f"DEBUG: Successfully generated doped mono: {name} (replaced {original_symbol} at index {doped_site_index})", level="DEBUG")
                yield doped_cell, name
            except Exception as e:
                log(f"WARN: Failed generating doped mono {name}: {e}", level="WARN")
                continue

    # Case 2: 二元合金へのドープ (三元系生成のログ強化)
    if len(species_list) >= 3:
        required_set = {'Al', 'Fe', 'Pt'}
        species_subset = [s for s in species_list if s in required_set]
        if len(species_subset) < 3:
             log(f"DEBUG: Skipping doped binary generation for ternary as species_list {species_list} does not contain all Al, Fe, Pt.", level="DEBUG")
             return

        possible_bases = list(combinations(species_subset, 2))

        for base_pair, base_crystal, a, (sc_name, sc_matrix) in product(
            possible_bases, base_structures_binary, lattice_constants, supercell_matrices.items()
        ):
            el1, el2 = base_pair
            dopant_element = (required_set - set(base_pair)).pop()

            formulas_to_try = []
            if base_crystal == 'L10': formulas_to_try = [f"{el1}{el2}"]
            elif base_crystal == 'L12': formulas_to_try = [f"{el1}3{el2}", f"{el2}3{el1}"]

            for formula in formulas_to_try:
                name = f"{formula}_{base_crystal}_a{a:.2f}_doped_{dopant_element}_sc{sc_name}"
                log(f"DEBUG: Trying doped binary to create ternary: {name}", level="DEBUG")
                unit_cell = None # Initialize unit_cell to None
                super_cell = None # Initialize super_cell to None
                try:
                    # --- Step 1: Generate binary base unit cell ---
                    unit_cell = bulk(formula, base_crystal, a=a)
                    if not unit_cell:
                        log(f"DEBUG: Step 1 FAILED - bulk returned None for base binary {formula} {base_crystal} a={a:.2f}. Skipping {name}.", level="DEBUG")
                        continue # Skip this combination if base generation fails
                    log(f"DEBUG: Step 1 SUCCESS - Generated base unit cell for {formula} {base_crystal} ({len(unit_cell)} atoms).", level="DEBUG")

                    # --- Step 2: Create supercell ---
                    super_cell = make_supercell(unit_cell, sc_matrix)
                    if not super_cell or len(super_cell) == 0:
                        log(f"DEBUG: Step 2 FAILED - make_supercell failed or returned empty for {name}. Skipping.", level="DEBUG")
                        continue # Skip if supercell creation fails
                    log(f"DEBUG: Step 2 SUCCESS - Created supercell for {name} ({len(super_cell)} atoms).", level="DEBUG")

                    # --- Step 3: Dope the supercell ---
                    doped_cell = super_cell.copy()
                    doped_site_index = 0 # Dope the first atom
                    original_symbol = doped_cell[doped_site_index].symbol
                    doped_cell[doped_site_index].symbol = dopant_element
                    log(f"DEBUG: Step 3 SUCCESS - Doped supercell for {name} (replaced {original_symbol} at index {doped_site_index} with {dopant_element}).", level="DEBUG")

                    # --- Step 4: Verify ternary composition and yield ---
                    final_symbols = doped_cell.get_chemical_symbols()
                    final_composition_set = set(final_symbols)
                    if final_composition_set == required_set:
                        final_composition_counts = {el: final_symbols.count(el) for el in final_composition_set}
                        log(f"DEBUG: Step 4 SUCCESS - Verified ternary composition for {name}: {final_composition_counts}. Yielding structure.", level="DEBUG")
                        yield doped_cell, name
                    else:
                        log(f"DEBUG: Step 4 FAILED - Doped structure {name} does not contain all required elements {required_set}. Got: {final_composition_set}. Skipping yield.", level="DEBUG")

                except ValueError as ve: # Catch specific ASE errors if possible
                    if unit_cell is None and f"Unknown structure: {base_crystal}" in str(ve):
                        # This error happens during bulk() call
                        log(f"DEBUG: Step 1 FAILED - bulk does not recognize '{base_crystal}' for formula {formula}. Skipping {name}.", level="DEBUG")
                    else:
                        # Other ValueErrors during bulk, make_supercell, or doping
                        log(f"WARN: ValueError during processing {name}: {ve}", level="WARN")
                except Exception as e: # Catch any other unexpected errors
                    # Log which step might have failed based on variable state
                    step_failed = "Step 1 (bulk)" if unit_cell is None else ("Step 2 (make_supercell)" if super_cell is None else "Step 3/4 (doping/verification)")
                    log(f"WARN: Unexpected error during {step_failed} for {name}: {e}", level="WARN")
                # No 'continue' here, error is caught and loop proceeds
# --- ★★★ 修正箇所ここまで ★★★ ---


# (generate_orthorhombic_candidates は変更なし)
def generate_orthorhombic_candidates(species_list: List[str]):
    """7) 代表的な斜方晶系プロトタイプ構造"""
    # ... (function content remains the same) ...
    lattice_constants_a = np.linspace(3.0, 7.0, 4)
    lattice_constants_b = np.linspace(3.0, 7.0, 4)
    lattice_constants_c = np.linspace(3.0, 7.0, 4)
    log("Generating candidates (Orthorhombic Prototypes)...", level="DEBUG")
    if len(species_list) < 1: return

    # --- α-Uranium (A20, spacegroup 63, Cmcm) ---
    for element, a, b, c in product(species_list, lattice_constants_a, lattice_constants_b, lattice_constants_c):
        name = f"{element}_alphaU_a{a:.2f}_b{b:.2f}_c{c:.2f}"
        log(f"DEBUG: Trying Orthorhombic alpha-U: {name}", level="DEBUG")
        try:
            # Wyckoff 4c position: (0, y, 1/4)
            atoms = ase_crystal(element, basis=[(0, 0.105, 0.25)], spacegroup=63, # Cmcm
                            cellpar=[a, b, c, 90, 90, 90], onduplicates='warn')
            if atoms:
                 log(f"DEBUG: Successfully generated alpha-U: {name}", level="DEBUG")
                 yield atoms, name
        except Exception as e:
            log(f"WARN: Failed generating alpha-U {name}: {e}", level="WARN") # traceback removed

    # --- CrB (B33, spacegroup 63, Cmcm) ---
    if len(species_list) >= 2:
        y_coords = np.linspace(0.1, 0.4, 3) # Internal coordinate y for Wyckoff 4c
        for (el1, el2), a, b, c, y1, y2 in product(
            permutations(species_list, 2), # Try both AB and BA
            lattice_constants_a, lattice_constants_b, lattice_constants_c, y_coords, y_coords
        ):
            if abs(y1 - y2) < 0.05: continue # Ensure distinct positions
            name = f"{el1}{el2}_CrB_a{a:.2f}_b{b:.2f}_c{c:.2f}_y{y1:.2f}_{y2:.2f}"
            log(f"DEBUG: Trying Orthorhombic CrB: {name}", level="DEBUG")
            try:
                # Both atoms are on Wyckoff 4c sites with different y parameters
                atoms = ase_crystal([el1, el2], basis=[(0, y1, 0.25), (0, y2, 0.25)], spacegroup=63,
                                cellpar=[a, b, c, 90, 90, 90], onduplicates='warn')
                if atoms:
                    log(f"DEBUG: Successfully generated CrB: {name}", level="DEBUG")
                    yield atoms, name
            except Exception as e:
                 log(f"WARN: Failed generating CrB {name}: {e}", level="WARN") # traceback removed

# --- ここまで構造生成関数 ---


# (get_covalent_radius, build_cluster_from_motifs, main は変更なし)
def get_covalent_radius(symbol: str) -> float:
    # ... (function content remains the same) ...
    try: return covalent_radii[atomic_numbers[symbol]]
    except (KeyError, IndexError): return 1.2 # Default radius if not found

def build_cluster_from_motifs(top_motifs: List[Dict], box_size: float = 20.0, max_atoms: int = 50) -> Tuple[Atoms, str]:
    # ... (function content remains the same) ...
    log("Building cluster directly from top motifs...", level="INFO")
    if not top_motifs: raise ValueError("Top motifs list is empty.")

    atoms = Atoms(cell=[box_size, box_size, box_size], pbc=True)
    name_parts = []
    added_motif_identifiers = set()

    # 1. Place the first motif
    initial_motif = top_motifs[0]
    motif_id = f"{initial_motif['type']}_{initial_motif.get('pair', initial_motif.get('triplet'))}_{initial_motif['range'][0]:.2f}_{initial_motif['range'][1]:.2f}"
    if initial_motif['type'] == 'distance':
        pair = initial_motif["pair"]; dist = np.mean(initial_motif["range"]); el1, el2 = pair.split('-')
        atoms.extend(Atoms([el1, el2], positions=[(0, 0, 0), (dist, 0, 0)])); name_parts.append(f"{pair}_d{dist:.2f}")
        added_motif_identifiers.add(motif_id)
    elif initial_motif['type'] == 'angle':
        triplet_str = initial_motif["triplet"]; angle_deg = np.mean(initial_motif["range"]); angle_rad = np.deg2rad(angle_deg)
        parts = triplet_str.replace('(', '').replace(')', '').split('-'); center_el = parts[-1]; neighbor_els = sorted(parts[:-1]) # Sort neighbors for consistency
        # Estimate bond distance based on covalent radii sum
        d = np.mean([get_covalent_radius(s) for s in [center_el] + neighbor_els]) * 2.0
        pos1 = [d, 0, 0]; pos2 = [d * np.cos(angle_rad), d * np.sin(angle_rad), 0]
        atoms.extend(Atoms([neighbor_els[0], center_el, neighbor_els[1]], positions=[pos1, (0, 0, 0), pos2])); name_parts.append(f"{triplet_str}_a{angle_deg:.1f}")
        added_motif_identifiers.add(motif_id)
    atoms.center(about=(box_size/2, box_size/2, box_size/2))

    # 2. Add subsequent motifs relative to existing atoms
    num_placement_attempts = 100 # Attempts per motif
    added_count = 0
    for motif in top_motifs[1:]:
        if len(atoms) >= max_atoms: break
        motif_id = f"{motif['type']}_{motif.get('pair', motif.get('triplet'))}_{motif['range'][0]:.2f}_{motif['range'][1]:.2f}"
        if motif_id in added_motif_identifiers: continue # Avoid adding the exact same motif range again

        added_this_motif = False
        for _ in range(num_placement_attempts):
            if not len(atoms): continue # Should not happen after first placement
            # Select a random existing atom as anchor
            anchor_idx = np.random.randint(len(atoms)); anchor_symbol = atoms.get_chemical_symbols()[anchor_idx]
            anchor_pos = atoms.positions[anchor_idx]
            pos_to_add, new_atom_symbol = None, None

            try:
                # --- Calculate position for the new atom ---
                if motif['type'] == 'distance':
                    pair_elements = motif['pair'].split('-'); target_dist = np.mean(motif['range'])
                    # Determine the symbol of the atom to add based on the anchor
                    if anchor_symbol == pair_elements[0]: new_atom_symbol = pair_elements[1]
                    elif anchor_symbol == pair_elements[1]: new_atom_symbol = pair_elements[0]
                    else: continue # Anchor atom doesn't match the motif pair
                    # Generate random direction vector
                    rand_vec = np.random.randn(3); norm = np.linalg.norm(rand_vec)
                    if norm < 1e-6: continue # Avoid zero vector
                    rand_vec /= norm # Normalize
                    pos_to_add = anchor_pos + rand_vec * target_dist

                elif motif['type'] == 'angle':
                    triplet_parts = motif['triplet'].replace('(', '').replace(')', '').split('-'); center_el = triplet_parts[-1]; neighbor_els = sorted(triplet_parts[:-1]) # Sort neighbors
                    target_angle_rad = np.deg2rad(np.mean(motif['range']))

                    if anchor_symbol != center_el: continue # Anchor must be the center atom

                    # Find existing neighbors of the anchor that match one of the triplet's neighbors
                    potential_neighbors = []
                    current_symbols = atoms.get_chemical_symbols()
                    for i in range(len(atoms)):
                        if i == anchor_idx: continue
                        dist_vec = atoms.positions[i] - anchor_pos
                        dist_vec -= atoms.cell.scaled_positions(dist_vec).round() @ atoms.cell # Apply MIC
                        # Use a generous cutoff based on covalent radii to find potential neighbors
                        cutoff_dist = (get_covalent_radius(anchor_symbol) + get_covalent_radius(current_symbols[i])) * 1.5
                        if np.linalg.norm(dist_vec) < cutoff_dist and current_symbols[i] in neighbor_els:
                             potential_neighbors.append(i)

                    if not potential_neighbors: continue # No suitable existing neighbor found
                    neighbor_idx = random.choice(potential_neighbors); neighbor_symbol = current_symbols[neighbor_idx]
                    # Determine the symbol of the new atom (the other neighbor in the triplet)
                    new_atom_symbol = next((s for s in neighbor_els if s != neighbor_symbol), neighbor_els[0]) # Find the other element

                    # Calculate position for the new atom to form the target angle
                    v1 = atoms.positions[neighbor_idx] - anchor_pos # Vector to existing neighbor
                    v1 -= atoms.cell.scaled_positions(v1).round() @ atoms.cell # Apply MIC
                    norm_v1 = np.linalg.norm(v1)
                    if norm_v1 < 1e-6: continue

                    # Create a vector perpendicular to v1
                    v_perp = np.random.randn(3)
                    v_perp -= v_perp.dot(v1 / norm_v1) * (v1 / norm_v1) # Gram-Schmidt orthogonalization
                    norm_v_perp = np.linalg.norm(v_perp)
                    if norm_v_perp < 1e-6: continue # Avoid zero vector
                    v_perp /= norm_v_perp # Normalize perpendicular vector

                    # Determine target distance for the new atom (based on covalent radii)
                    target_dist_new = (get_covalent_radius(anchor_symbol) + get_covalent_radius(new_atom_symbol))
                    # Calculate new vector direction using angle and perpendicular vector
                    v_new_dir = (v1 / norm_v1) * np.cos(target_angle_rad) + v_perp * np.sin(target_angle_rad)
                    v_new = target_dist_new * v_new_dir # Scale to target distance
                    pos_to_add = anchor_pos + v_new

            except Exception as e_pos:
                 log(f"DEBUG: Error calculating position for motif {motif_id}: {e_pos}\n{traceback.format_exc()}", level="DEBUG")
                 continue # Try next attempt if calculation fails

            # --- Check if the position is valid (not too close to existing atoms) ---
            if pos_to_add is not None and new_atom_symbol is not None:
                too_close = False; min_dist_allowed_factor = 0.80 # Allow atoms slightly closer than sum of covalent radii
                for existing_idx, existing_pos in enumerate(atoms.positions):
                    dist_vec = pos_to_add - existing_pos
                    dist_vec -= atoms.cell.scaled_positions(dist_vec).round() @ atoms.cell # MIC
                    dist_sq = np.dot(dist_vec, dist_vec)
                    # Minimum allowed distance based on covalent radii
                    min_r1 = get_covalent_radius(new_atom_symbol); min_r2 = get_covalent_radius(atoms.get_chemical_symbols()[existing_idx])
                    min_dist_allowed = (min_r1 + min_r2) * min_dist_allowed_factor
                    if dist_sq < min_dist_allowed**2:
                        too_close = True; break
                if not too_close:
                    atoms.append(new_atom_symbol); atoms.positions[-1] = pos_to_add % np.diag(atoms.cell) # Add atom, wrap coordinates
                    added_this_motif = True; break # Successfully added atom for this motif
        if added_this_motif:
            # Add motif identifier to name and set
            name_parts.append(motif.get('pair', motif.get('triplet')).replace('(','').replace(')',''))
            added_motif_identifiers.add(motif_id); added_count += 1

    log(f"Added {added_count} unique motifs to the initial cluster. Total atoms: {len(atoms)}", level="INFO")
    # Create a unique name from added motifs
    unique_name_parts = []; seen_parts = set()
    for part in name_parts:
        if part not in seen_parts: unique_name_parts.append(part); seen_parts.add(part)
    name = "cluster_from_" + "_".join(unique_name_parts[:4]) # Limit name length

    # Optional: Perform a quick LJ relaxation
    if len(atoms) > 1:
        try:
            atoms.calc = LennardJones()
            opt = BFGS(atoms, logfile=None) # Suppress optimizer log
            opt.run(fmax=1.0, steps=10) # Limited steps for pre-relaxation
        except Exception as e_lj_cluster:
            log(f"WARN: LJ pre-relaxation failed for cluster {name}: {e_lj_cluster}", level="WARN")

    return atoms, name

# design_surrogate_structures.py の main 関数修正案

def main():
    parser = argparse.ArgumentParser(description="Design surrogate structures to match key motifs.")
    parser.add_argument('--checkpoint-dir', '-c', type=Path, required=True, help="Path to the experiment's checkpoint directory containing key_motifs.json.")
    args = parser.parse_args()

    score_log_path = args.checkpoint_dir / "template_scores.log"
    saved_files_count = 0

    try:
        score_log_path.parent.mkdir(parents=True, exist_ok=True)
        with io.open(score_log_path, 'w', encoding='utf-8') as score_log_file_handle:
            log(f"Logging all template scores to: {score_log_path}", file_handle=score_log_file_handle)
            # (スコアリング関数の説明ログは変更なし)
            log("Using scoring function 'score_structure' based on the formula:", file_handle=score_log_file_handle)
            log("  Score(S) = [ Σ_{m_d ∈ TargetDistances} Count(m_d, S) * Score(m_d)", file_handle=score_log_file_handle)
            log("             + Σ_{m_a ∈ TargetAngles} Count(m_a, S) * Score(m_a) ]", file_handle=score_log_file_handle)
            log("             - Penalty(S) [for atoms closer than 0.85 * sum_covalent_radii]", file_handle=score_log_file_handle)
            log("Where Count(m, S) is the number of times motif m occurs in structure S.", file_handle=score_log_file_handle)


            # --- 設定とモチーフの読み込み (変更なし) ---
            key_motifs_path = args.checkpoint_dir / "key_motifs.json"
            output_dir = args.checkpoint_dir / "dft_candidates"
            output_dir.mkdir(parents=True, exist_ok=True)
            if not key_motifs_path.exists():
                raise FileNotFoundError(f"key_motifs.json not found in '{args.checkpoint_dir}'. Please run extract_key_motifs.py first.")
            with open(key_motifs_path, 'r', encoding='utf-8') as f: target_motifs = json.load(f)

            config_used_path = args.checkpoint_dir / "config_used.json"
            if not config_used_path.exists():
                raise FileNotFoundError(f"config_used.json not found in '{args.checkpoint_dir}'. Cannot proceed.")
            with open(config_used_path, 'r', encoding='utf-8') as f: config_data = json.load(f)
            SPECIES = config_data.get('SPECIES', [])
            if not SPECIES:
                raise ValueError("SPECIES not defined in config_used.json.")
            log(f"Target species from config: {SPECIES}", "INFO", file_handle=score_log_file_handle)

            required_elements = set()
            for motif in target_motifs.get("target_distances", []):
                elements = motif["pair"].split('-')
                required_elements.update(elements)
            for motif in target_motifs.get("target_angles", []):
                elements = motif["triplet"].replace('(', '').replace(')', '').split('-')
                required_elements.update(elements)
            log(f"Required elements based on key motifs: {required_elements}", "INFO", file_handle=score_log_file_handle)

            log("Starting surrogate structure design and search...", file_handle=score_log_file_handle)

            # --- ★★★ Step 1: テンプレート探索と最良構造の記録 ★★★ ---
            # best_structure_overall の代わりにテンプレート専用の変数を用意
            best_structure_template: Optional[Atoms] = None
            best_score_template: float = -np.inf
            best_name_template: str = ""

            candidate_generators = [
                generate_elemental_candidates,
                generate_simple_prototype_candidates,
                generate_intermetallic_candidates,
                generate_tcp_candidates,
                generate_laves_candidates,
                generate_doped_alloy_candidates,
                generate_orthorhombic_candidates,
            ]

            log("Step 1: Searching all crystal templates...", "INFO", file_handle=score_log_file_handle)
            total_candidates = 0
            scored_candidates = 0
            for generator_func_ref in candidate_generators:
                generator_name = generator_func_ref.__name__.replace('generate_', '').replace('_candidates', '')
                log(f"  -> Scoring templates from: {generator_name}", "INFO", file_handle=score_log_file_handle)
                pbar_desc = f"Scoring {generator_name}"
                try:
                    candidate_count_in_gen = 0
                    generator_instance = generator_func_ref(SPECIES)
                    for atoms, name in tqdm(generator_instance, desc=pbar_desc, leave=False):
                        if not atoms or len(atoms) == 0: continue
                        candidate_count_in_gen += 1
                        total_candidates += 1
                        structure_elements = set(atoms.get_chemical_symbols())

                        if not required_elements.issubset(structure_elements):
                            score_log_file_handle.write(f"Candidate: {name}, Score: SKIPPED (missing required elements: {required_elements - structure_elements})\n")
                            continue

                        relaxed_atoms = atoms.copy()
                        try:
                            compatible_elements = all(el in atomic_numbers and atomic_numbers[el] in covalent_radii for el in structure_elements)
                            if compatible_elements:
                                relaxed_atoms.calc = LennardJones()
                                uf = ExpCellFilter(relaxed_atoms)
                                opt = BFGS(uf, logfile=None)
                                opt.run(fmax=1.0, steps=15)
                        except Exception as e_relax:
                            log(f"WARN: LJ relaxation failed for {name}: {e_relax}. Scoring unrelaxed structure.", level="WARN", file_handle=score_log_file_handle)
                            relaxed_atoms = atoms

                        score = score_structure(relaxed_atoms, target_motifs, name, file_handle=score_log_file_handle)
                        scored_candidates += 1
                        score_log_file_handle.write(f"Candidate: {name}, Score: {score:.4f}\n")

                        # --- ★★★ テンプレート最良スコアの更新 ★★★ ---
                        if score > best_score_template:
                            best_score_template = score
                            best_structure_template = relaxed_atoms.copy()
                            best_name_template = name
                            log(f"  ** New best TEMPLATE found: {best_name_template} (Score: {best_score_template:.4f}) **", "INFO", file_handle=score_log_file_handle)

                    if candidate_count_in_gen == 0:
                         log(f"  -> No candidates generated by {generator_name}.", "DEBUG", file_handle=score_log_file_handle)
                except Exception as gen_e:
                     log(f"Error during candidate generation or scoring for {generator_name}: {gen_e}\n{traceback.format_exc()}", "ERROR", file_handle=score_log_file_handle)
                     continue

            log(f"Finished searching {total_candidates} template structures. Scored {scored_candidates} candidates containing required elements ({required_elements}).", "INFO", file_handle=score_log_file_handle)
            if best_structure_template:
                log(f"Best score from templates: {best_score_template:.4f} ({best_name_template})", "INFO", file_handle=score_log_file_handle)
            else:
                log("No suitable template structure found containing all required elements.", "WARN", file_handle=score_log_file_handle)


            # --- ★★★ Step 2: クラスター生成と記録 ★★★ ---
            log("Step 2: Building and scoring a direct cluster from key motifs...", "INFO", file_handle=score_log_file_handle)
            # クラスター用の変数を初期化
            cluster_structure: Optional[Atoms] = None
            cluster_name: str = ""
            cluster_score: float = -np.inf

            all_motifs = target_motifs.get("target_distances", []) + target_motifs.get("target_angles", [])
            if not all_motifs:
                log("No key motifs found in key_motifs.json. Cannot generate a cluster.", level="WARN", file_handle=score_log_file_handle)
            else:
                all_motifs.sort(key=lambda x: x.get("score", 0), reverse=True)
                try:
                    # build_cluster_from_motifs は Atoms と name を返す
                    generated_cluster_structure, generated_cluster_name = build_cluster_from_motifs(all_motifs[:10], max_atoms=30)
                    if generated_cluster_structure and len(generated_cluster_structure) > 0:
                        # 生成されたクラスターを記録
                        cluster_structure = generated_cluster_structure.copy() # LJ緩和済み
                        cluster_name = generated_cluster_name
                        # スコアを計算して記録
                        cluster_score = score_structure(cluster_structure, target_motifs, cluster_name, file_handle=score_log_file_handle)
                        log(f"  - Generated Cluster: '{cluster_name}', Score: {cluster_score:.4f}", level="INFO", file_handle=score_log_file_handle)
                        score_log_file_handle.write(f"Candidate (Cluster): {cluster_name}, Score: {cluster_score:.4f}\n")
                    else:
                        log("Cluster generation did not produce a valid structure.", level="WARN", file_handle=score_log_file_handle)
                except Exception as e_build_cluster:
                    log(f"Failed to build or score cluster directly: {e_build_cluster}\n{traceback.format_exc()}", level="ERROR", file_handle=score_log_file_handle)


            # --- ★★★ Step 3: テンプレート最良とクラスター構造の保存 ★★★ ---
            log("Step 3: Saving candidate structure(s)...", "INFO", file_handle=score_log_file_handle)

            structures_to_save = []
            # テンプレート最良構造を追加
            if best_structure_template is not None:
                structures_to_save.append({
                    "atoms": best_structure_template,
                    "name": best_name_template,
                    "score": best_score_template,
                    "type": "template"
                })
            else:
                 log("No best template structure found to save.", level="WARN", file_handle=score_log_file_handle)

            # クラスター構造を追加
            if cluster_structure is not None:
                 structures_to_save.append({
                     "atoms": cluster_structure,
                     "name": cluster_name,
                     "score": cluster_score,
                     "type": "cluster"
                 })
            else:
                 log("No cluster structure generated to save.", level="WARN", file_handle=score_log_file_handle)

            # --- 保存処理 ---
            if not structures_to_save:
                log("No structures (neither template nor cluster) are available to save.", level="ERROR", file_handle=score_log_file_handle)
            else:
                log(f"Attempting to save {len(structures_to_save)} final structure(s)...", "INFO", file_handle=score_log_file_handle)
                for candidate in structures_to_save:
                    final_atoms = candidate["atoms"]
                    original_name = candidate["name"]
                    structure_type = candidate["type"]
                    score = candidate["score"]

                    # ファイル名を生成（タイプを含める）
                    safe_name = "".join(c if c.isalnum() or c in ['-', '_'] else '_' for c in original_name)[:80] # ファイル名を短縮
                    output_poscar_path = output_dir / f"best_{structure_type}_{safe_name}.poscar"

                    try:
                        # 原子間距離チェック
                        all_dists_final = final_atoms.get_all_distances(mic=True)
                        symbols_final = final_atoms.get_chemical_symbols()
                        too_close_final = False
                        close_warnings = []
                        for i, j in combinations(range(len(final_atoms)), 2):
                            min_allowed_dist_final = (covalent_radii[atomic_numbers[symbols_final[i]]] + covalent_radii[atomic_numbers[symbols_final[j]]]) * 0.80
                            if all_dists_final[i, j] < min_allowed_dist_final:
                                warn_msg = f"Warning: Atoms {i}({symbols_final[i]})-{j}({symbols_final[j]}) are very close ({all_dists_final[i, j]:.3f} Å, threshold={min_allowed_dist_final:.3f}Å) in the final '{structure_type}' structure '{original_name}'."
                                log(warn_msg, level="WARN", file_handle=score_log_file_handle)
                                too_close_final = True
                                close_warnings.append(warn_msg)

                        # POSCARファイル書き込み
                        write(output_poscar_path, final_atoms, format='vasp', vasp5=True, sort=True, direct=True)
                        log(f"Saved best '{structure_type}' structure ('{original_name}', Score: {score:.4f}) to: {output_poscar_path}", "INFO", file_handle=score_log_file_handle)
                        print(f"\n>>>> Next Action: Please perform DFT relaxation (e.g., ISIF=2 or 3) on:\n{output_poscar_path.resolve()}\n")
                        score_log_file_handle.write(f"\n>>>> Next Action: Please perform DFT relaxation (e.g., ISIF=2 or 3) on:\n{output_poscar_path.resolve()}\n")

                        if too_close_final:
                            warn_msg_final = f">>>> Warning: The '{structure_type}' structure contains atoms that are very close. Consider adjusting relaxation parameters or manually inspecting before DFT.\n"
                            print(warn_msg_final)
                            score_log_file_handle.write(warn_msg_final)
                        saved_files_count += 1

                    except Exception as e_write:
                        log(f"Error saving POSCAR file for '{structure_type}' structure '{original_name}': {e_write}\n{traceback.format_exc()}", level="ERROR", file_handle=score_log_file_handle)

            if saved_files_count == 0:
                log("No POSCAR files were saved successfully.", level="ERROR", file_handle=score_log_file_handle)
            else:
                log(f"Successfully saved {saved_files_count} POSCAR file(s).", "INFO", file_handle=score_log_file_handle)


        log(f"Score log saved to {score_log_path}")

    # ...(エラー処理部分は変更なし)...
    except (IOError, FileNotFoundError, ValueError) as e_setup:
        log(f"An error occurred during setup or processing: {e_setup}", level="ERROR")
        sys.exit(1)
    except Exception as e_unexpected:
        log(f"An unexpected error occurred: {e_unexpected}\n{traceback.format_exc()}", level="ERROR")
        sys.exit(1)

    if saved_files_count == 0:
         log("Script finished, but no POSCAR files were saved. Check logs for errors.", level="ERROR")
         sys.exit(1)

if __name__ == '__main__':
    main()