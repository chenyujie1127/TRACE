import os
import json
from dataclasses import dataclass
from types import SimpleNamespace
from typing import List, Dict, Any, Optional

import torch
import dgl
import numpy as np
from rdkit import Chem

from model.model import ReactionConditionPredictor 

def one_of_k_encoding_unk(x, allowable_set):
    if x not in allowable_set:
        x = allowable_set[-1]
    return [x == s for s in allowable_set]

def get_ring_size_type(atom, ring_sizes):
    return [1 if atom.IsInRingSize(size) else 0 for size in ring_sizes]

def get_atom_features(atom, use_chirality=True, explicit_H=True):
   
    from rdkit import Chem as RDChem

    results = one_of_k_encoding_unk(
        atom.GetSymbol(),
        ['Ag', 'Al', 'As', 'Au', 'B', 'Ba', 'Bi', 'Br', 'C', 'Ca', 'Cd', 'Ce',
         'Cl', 'Co', 'Cr', 'Cu', 'F', 'Fe', 'Ga', 'Gd', 'Ge', 'H', 'Hf', 'Hg',
         'I', 'K', 'La', 'Li', 'Mg', 'Mn', 'Mo', 'N', 'Na', 'Ni', 'O', 'Os',
         'P', 'Pb', 'Pd', 'Pt', 'Rb', 'Rh', 'Ru', 'S', 'Sb', 'Se', 'Si', 'Sm',
         'Sn', 'Tb', 'Te', 'Ti', 'Tl', 'U', 'V', 'W', 'Xe', 'Y', 'Zn', 'Zr',
         'Other']
    ) + \
        one_of_k_encoding_unk(atom.GetDegree(), list(range(0, 11))) + \
        one_of_k_encoding_unk(atom.GetFormalCharge(),
                              [-4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 'Other']) + \
        one_of_k_encoding_unk(atom.GetNumRadicalElectrons(),
                              [0, 1, 2, 'Other']) + \
        one_of_k_encoding_unk(atom.GetHybridization(), [
            RDChem.rdchem.HybridizationType.SP,
            RDChem.rdchem.HybridizationType.SP2,
            RDChem.rdchem.HybridizationType.SP3,
            RDChem.rdchem.HybridizationType.SP3D,
            RDChem.rdchem.HybridizationType.SP3D2,
            'Other'
        ]) + \
        [atom.GetIsAromatic()] + \
        get_ring_size_type(atom, [3, 4, 5, 6, 7, 8])

    if not explicit_H:
        results += one_of_k_encoding_unk(atom.GetTotalNumHs(), list(range(0, 5)))

    if use_chirality:
        try:
            results += one_of_k_encoding_unk(atom.GetProp('_CIPCode'), ['R', 'S'])
        except Exception:
            results += [False, False]
        results += [atom.HasProp('_ChiralityPossible')]

    return np.array(results, dtype=np.float32)


def get_bond_features(bond, use_chirality=True):
    from rdkit import Chem as RDChem

    bt = bond.GetBondType()
    bond_feats = [
        bt == RDChem.rdchem.BondType.SINGLE,
        bt == RDChem.rdchem.BondType.DOUBLE,
        bt == RDChem.rdchem.BondType.TRIPLE,
        bt == RDChem.rdchem.BondType.AROMATIC,
        bond.GetIsConjugated(),
        bond.IsInRing()
    ]
    if use_chirality:
        bond_feats += one_of_k_encoding_unk(
            str(bond.GetStereo()),
            ["STEREONONE", "STEREOANY", "STEREOZ", "STEREOE"]
        )
    return np.array(bond_feats, dtype=np.float32)


bt_to_electron = {
    Chem.rdchem.BondType.SINGLE: 2,
    Chem.rdchem.BondType.DOUBLE: 4,
    Chem.rdchem.BondType.TRIPLE: 6,
    Chem.rdchem.BondType.AROMATIC: 3
}


def construct_reaction_graph_with_orifeature(reactant_smiles_list, product_smiles_list, reactioninfo=None):

    roles = []
    mols = []
    mol_offsets = []
    edge_list = []
    atom_offset = 0
    mol_ids = []
    node_features = []
    bond_features = []

    bond_electrons = []
    lone_pair_electrons = []

    from rdkit.Chem import GetPeriodicTable
    tbl = Chem.GetPeriodicTable()

    def count_lone_pairs(atom):
        v = tbl.GetNOuterElecs(atom.GetAtomicNum())
        c = atom.GetFormalCharge()
        b = sum([bond.GetBondTypeAsDouble() for bond in atom.GetBonds()])
        h = atom.GetTotalNumHs()
        return v - c - b - h

    if reactioninfo is not None and "rxn_smi" in reactioninfo:
        rxn_smi = reactioninfo["rxn_smi"]
        reactant_smi, product_smi = rxn_smi.split('>>')
        reactant_smiles, product_smiles = reactant_smi.split("."), product_smi.split(".")
    else:
        reactant_smiles, product_smiles = reactant_smiles_list, product_smiles_list

    for smiles in reactant_smiles + product_smiles:
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            mols.append(mol)
        else:
            print(f"molecule {smiles} can not parse, debug")
            return None

    num_atoms_total = sum(mol.GetNumAtoms() for mol in mols)
    if num_atoms_total == 0:
        return None

    from collections import defaultdict
    mapnum_to_node_indices = defaultdict(list)

    for i, mol in enumerate(mols):
        # 0: reactant, 1: product
        role = 0 if i < len(reactant_smiles) else 1
        num_atoms = mol.GetNumAtoms()
        roles.extend([role] * num_atoms)

        for j, atom in enumerate(mol.GetAtoms()):
            feat = get_atom_features(atom)
            cal_lone_pair = count_lone_pairs(atom)

            node_features.append(feat)
            mol_ids.append(len(mol_offsets))
            lone_pair_electrons.append(cal_lone_pair)

            if atom.HasProp('molAtomMapNumber'):
                mapnum = int(atom.GetProp('molAtomMapNumber'))
                global_idx = atom_offset + j
                mapnum_to_node_indices[mapnum].append(global_idx)

        for bond in mol.GetBonds():
            feat = get_bond_features(bond)
            e = bond.GetBondType()

            start = bond.GetBeginAtomIdx()
            end = bond.GetEndAtomIdx()

            start += atom_offset
            end += atom_offset
            edge_list.append((start, end))
            edge_list.append((end, start))
            bond_features.append(feat)
            bond_features.append(feat)
            bond_electrons.append(bt_to_electron[e])
            bond_electrons.append(bt_to_electron[e])

        mol_offsets.append(atom_offset)
        atom_offset += num_atoms

    if not edge_list:
        return None

    src, dst = zip(*edge_list)
    num_atoms_total = len(node_features)
    dgl_graph = dgl.graph((torch.tensor(src), torch.tensor(dst)), num_nodes=num_atoms_total)

    node_features_tensor = torch.tensor(np.array(node_features), dtype=torch.float32)
    bond_features_tensor = torch.tensor(np.array(bond_features), dtype=torch.float32)

    lone_pair_tensor = torch.tensor(np.array(lone_pair_electrons), dtype=torch.float32)
    bond_electrons_tensor = torch.tensor(np.array(bond_electrons), dtype=torch.float32)

    mol_ids = torch.tensor(mol_ids, dtype=torch.long)

    reaction_center_label = torch.zeros(num_atoms_total, dtype=torch.float32)
    if reactioninfo is not None:
        for mapnum in reactioninfo.get("core", []):
            for idx in mapnum_to_node_indices.get(mapnum, []):
                reaction_center_label[idx] = 1.0

    reaction_center_bonds = set()
    if reactioninfo is not None:
        for edit in reactioninfo.get("core_edits", []):
            a1, a2, _, _ = edit.split(":")
            a1, a2 = int(a1), int(a2)
            if a2 == 0:
                continue
            for idx1 in mapnum_to_node_indices.get(a1, []):
                for idx2 in mapnum_to_node_indices.get(a2, []):
                    if roles[idx1] == roles[idx2]:
                        reaction_center_bonds.add(frozenset([idx1, idx2]))

    dgl_graph.ndata['features'] = node_features_tensor
    dgl_graph.ndata['mol_id'] = mol_ids
    dgl_graph.edata['features'] = bond_features_tensor
    dgl_graph.edata['bond_electron'] = bond_electrons_tensor
    dgl_graph.ndata['role'] = torch.tensor(roles, dtype=torch.long)

    zero_feat = torch.zeros(bond_features_tensor.shape[1])

    dgl_graph = dgl.add_self_loop(
        dgl_graph,
        edge_feat_names=["features", "bond_electron"],
        fill_data={"features": zero_feat, "bond_electron": lone_pair_tensor}
    )

    num_edges = dgl_graph.num_edges()
    num_nodes = dgl_graph.num_nodes()
    dgl_graph.edata['bond_electron'][-num_nodes:] = lone_pair_tensor

    etype = torch.zeros(num_edges, dtype=torch.long)
    etype[-num_nodes:] = 1
    dgl_graph.edata['etype'] = etype

    bond_center_label = torch.zeros(dgl_graph.num_edges(), dtype=torch.float32)
    src, dst = dgl_graph.edges()
    for eid in range(dgl_graph.num_edges()):
        i, j = src[eid].item(), dst[eid].item()
        if frozenset([i, j]) in reaction_center_bonds:
            bond_center_label[eid] = 1.0

    dgl_graph.ndata['reaction_center'] = reaction_center_label
    dgl_graph.edata['reaction_center'] = bond_center_label

    return dgl_graph


@dataclass
class ReactionAPIConfig:
    model_path: str = "checkpoint/best_model.pth"
    dataset_root: str = "data/USPTO_condition_final"
    database_fname: str = "USPTO_condition.csv"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    d_model: int = 256
    embed_dim: int = 256
    input_size: int = 300
    num_pers: int = 2
    hidden_size: int = 32
    metric_type: str = "attention"
    top_k: int = 10
    graph_type: str = "prob"
    feature_denoise: bool = False

class ReactionConditionAPI:
    def __init__(self, config: ReactionAPIConfig):
        self.config = config
        self.device = torch.device(config.device)

        self.condition_label_mapping = self._load_condition_label_mapping(
            config.dataset_root, config.database_fname
        )

        self.args = SimpleNamespace(
            d_model=config.d_model,
            embed_dim=config.embed_dim,
            input_size=config.input_size,
            num_pers=config.num_pers,
            hidden_size=config.hidden_size,
            metric_type=config.metric_type,
            top_k=config.top_k,
            graph_type=config.graph_type,
            feature_denoise=config.feature_denoise,
            device=self.device
        )

        self.model = self._load_model(
            config.model_path,
            self.args,
            self.condition_label_mapping,
            self.device
        )

    def _load_condition_label_mapping(self, dataset_root: str, database_fname: str):
        
        json_path = os.path.join(dataset_root, "condition_split_5_dict_final.json")
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        catalyst1 = data['catalyst1']
        solvent1 = data['solvent1']
        solvent2 = data['solvent2']
        reagent1 = data['reagent1']
        reagent2 = data['reagent2']

        id_to_catalyst1 = {idx: name for idx, name in enumerate(catalyst1)}
        id_to_solvent1 = {idx: name for idx, name in enumerate(solvent1)}
        id_to_solvent2 = {idx: name for idx, name in enumerate(solvent2)}
        id_to_reagent1 = {idx: name for idx, name in enumerate(reagent1)}
        id_to_reagent2 = {idx: name for idx, name in enumerate(reagent2)}

        return (
            id_to_catalyst1,
            id_to_solvent1,
            id_to_solvent2,
            id_to_reagent1,
            id_to_reagent2,
        )

    def _load_model(self, model_path, args, condition_label_mapping, device):
        model = ReactionConditionPredictor(
            args=args,
            d_model=args.d_model,
            condition_label_mapping=condition_label_mapping,
        ).to(device)

        ckpt = torch.load(model_path, map_location=device)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            state = ckpt["model_state_dict"]
        else:
            state = ckpt

        model.load_state_dict(state, strict=False)
        model.eval()
        print(model)
        print(f"[ReactionConditionAPI] Model loaded from {model_path}")
        return model

    def _idx2condition(self, idx: List[int]) -> List[str]:
        mapping_dict = {
            0: self.condition_label_mapping[0],
            1: self.condition_label_mapping[1],
            2: self.condition_label_mapping[2],
            3: self.condition_label_mapping[3],
            4: self.condition_label_mapping[4],
        }
        cond_list = []
        for i, x in enumerate(idx):
            cond_list.append(mapping_dict[i].get(x, f"UNK_{x}"))
        return cond_list

    def _build_single_graph(self, reaction_smi: str):
        try:
            reactants, products = reaction_smi.split(">>")
        except ValueError:
            raise ValueError(f"Invalid reaction SMILES: {reaction_smi}, should be like 'A.B>>C.D'")

        reactant_smiles = reactants.split(".")
        product_smiles = products.split(".")

        reaction_info = {
            "rxn_smi": reaction_smi,
            "core": [],
            "core_edits": [],
            "lg_edits": [],
        }

        ib_graph = construct_reaction_graph_with_orifeature(
            reactant_smiles, product_smiles, reactioninfo=reaction_info
        )
        if ib_graph is None:
            raise RuntimeError(f"Failed to construct graph for reaction: {reaction_smi}")

        mol_ids = ib_graph.ndata['mol_id']
        src, dst = ib_graph.edges()
        mol_graphs = []
        for mol_id in mol_ids.unique():
            node_mask = (mol_ids == mol_id)
            edge_mask = node_mask[src] & node_mask[dst]
            subgraph = dgl.edge_subgraph(ib_graph, edge_mask)
            mol_graphs.append(subgraph)
        mol_graph = dgl.batch(mol_graphs)

        return ib_graph.to(self.device), mol_graph.to(self.device)

    def _build_graph_batch(self, reaction_smi_list):
        ib_graph_list = []
        mol_graph_list = []

        for smi in reaction_smi_list:
            ib, mol = self._build_single_graph(smi)
            ib_graph_list.append(ib)
            mol_graph_list.append(mol)

        return dgl.batch(ib_graph_list).to(self.device), dgl.batch(mol_graph_list).to(self.device)

    def predict_batch(self, reaction_smi_list, topk=15):

        ib_batch, mol_batch = self._build_graph_batch(reaction_smi_list)
        node_features = ib_batch.ndata['features']
        # from ipdb import set_trace;set_trace()

        with torch.no_grad():
            tgt_tokens, scores = self.model.translate(
                g=ib_batch,
                node_features=node_features,
                node_types=None,
                edge_types=None,
                max_len=5,
                beam=None,
                pfp=None,
                rfp=None,
                product_graph=mol_batch
            )

        batch_size = len(reaction_smi_list)
        out = []
        ptr = 0
        
        scores = torch.log(scores)

        for i in range(batch_size):
            k_tokens = tgt_tokens[i].cpu()
            k_scores = scores[i].cpu()

            preds = []
            for tk, sc in zip(k_tokens[:topk], k_scores[:topk]):
                preds.append({
                    "tokens": tk.tolist(),
                    "conditions": self._idx2condition(tk.tolist()),
                    "score": float(sc.item())
                })
            out.append(preds)

        return out

if __name__ == "__main__":

    cfg = ReactionAPIConfig(
        model_path="checkpoint/best_model.pth",
        dataset_root="data/USPTO_condition_final",
        database_fname="USPTO_condition.csv",
        device="cuda"
    )

    api = ReactionConditionAPI(cfg)

    smi_list = ["NC(=O)Nc1ccccc1Br.O=C(O)c1cccc(B(O)O)c1>>NC(=O)Nc1ccccc1-c1cccc(C(=O)O)c1"]
    
    all_preds = api.predict_batch(smi_list, topk=15)
    
    for smi, preds in zip(smi_list, all_preds):
        print(f"\nReaction: {smi}")
        print("Top-{} predictions:".format(len(preds)))
        for i, p in enumerate(preds, 1):
            print(f"  #{i}: {p['conditions']}  (score={p['score']:.4f})")